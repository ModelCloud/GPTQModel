# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed LocateAnything text and structured localization from prepared media."""

from types import SimpleNamespace

import torch
from torch import nn

from .dimensions import StandaloneConfigBoundary
from .checkpoint_metadata import checkpoint_config
from .llama import StandaloneQwen2, StandaloneQwen3, _AppendCache
from .llava import StandaloneLlava, _ModalPrefill
from .locateanything_masks import apply_cached_window, apply_uncached_windows, causal_visibility
from .locateanything_sampling import build_token_ids, handle_pattern, select_multi_position
from .locateanything_vision import MoonViT
from .model_config import _positive_int


_DECODERS = {"Qwen2ForCausalLM": StandaloneQwen2, "Qwen3ForCausalLM": StandaloneQwen3}
_GENERATION_MODES = ("slow", "fast", "hybrid")


class _MoonVision(MoonViT, nn.Module):
    def __init__(self, config):
        super().__init__()
        config = dict(config)
        if config.get("model_type", "moonvit") != "moonvit" or config.get("merge_kernel_size", [2, 2]) != [2, 2]:
            raise ValueError("LocateAnything requires a MoonViT tower with a 2 by 2 patch merge")
        defaults = {
            "hidden_size": 1152, "num_attention_heads": 16, "layers_hidden": 27, "intermediate_size": 4304,
            "patch_size": 14, "init_pos_emb_height": 64, "init_pos_emb_width": 64,
        }
        geometry = {key: _positive_int(config.get(key, value), key) for key, value in defaults.items()}
        if geometry["hidden_size"] % (4 * geometry["num_attention_heads"]):
            raise ValueError("MoonViT attention head width must be divisible by four")
        self.patch_size = geometry["patch_size"]
        self.width = geometry["hidden_size"]
        self.build_vision(SimpleNamespace(**geometry, merge_kernel_size=(2, 2), _attn_implementation="sdpa"))

    def forward(self, pixel_values, grid_hws):
        if (
            not isinstance(pixel_values, torch.Tensor) or not pixel_values.is_floating_point()
            or pixel_values.ndim != 4 or pixel_values.shape[1:] != (3, self.patch_size, self.patch_size)
        ):
            raise ValueError("LocateAnything pixel_values must contain normalized CHW patches")
        grid = torch.as_tensor(grid_hws, device=pixel_values.device)
        if (
            grid.ndim != 2 or not grid.size(0) or grid.size(1) != 2 or grid.dtype not in (torch.int32, torch.int64)
            or bool(((grid < 2) | (grid > 512) | grid.remainder(2).ne(0)).any())
            or int(grid.prod(-1).sum()) != pixel_values.size(0)
        ):
            raise ValueError("LocateAnything grids must cover the patches in even row and column pairs")
        return super().forward(pixel_values, grid)


class _LocalizationCache:
    """Commit the real prefix K/V and expose proposal K/V only to its current attention step."""

    def __init__(self, layers):
        self.prefix = _AppendCache((None,) * layers)
        self.proposal_length = 0

    def get_seq_length(self, layer_idx=None):
        return self.prefix.get_seq_length(layer_idx)

    def update(self, key, value, index):
        proposal = self.proposal_length
        if not proposal:
            return self.prefix.update(key, value, index)
        committed = key.size(-2) - proposal
        if committed:
            stable_key, stable_value = key[:, :, :committed], value[:, :, :committed]
            if index not in self.prefix.layers:
                stable_key, stable_value = stable_key.clone(), stable_value.clone()
            self.prefix.update(stable_key, stable_value, index)
        return self.prefix.preview(key[:, :, committed:], value[:, :, committed:], index)


class StandaloneLocateAnything(nn.Module, metaclass=StandaloneConfigBoundary):
    family = "locateanything"
    processor_options = frozenset({"pixel_values", "image_grid_hws", "visual_features"})
    tied_embedding_key = "language_model.model.embed_tokens.weight"
    tied_head_key = "language_model.lm_head.weight"

    def __init__(self, config):
        super().__init__()
        text = config.get("text_config")
        if (
            config.get("model_type") != self.family or not isinstance(text, dict)
            or config.get("use_backbone_lora", 0) != 0 or config.get("use_llm_lora", 0) != 0
        ):
            raise ValueError("Expected a LocateAnything checkpoint with its base vision and language weights")
        architectures = text.get("architectures") or ["Qwen2ForCausalLM"]
        if len(architectures) != 1 or architectures[0] not in _DECODERS:
            raise ValueError("LocateAnything requires a Qwen2 or Qwen3 decoder")
        decoder = _DECODERS[architectures[0]]
        self.config = dict(config)
        self.qwen2 = decoder is StandaloneQwen2
        self.tied_weights = text.get("tie_word_embeddings", False)
        self.language_model = decoder({
            **text, "model_type": decoder.family, "quantization_config": config.get("quantization_config"),
        })
        if self.qwen2 and self.language_model.mixed_windows:
            raise ValueError("LocateAnything Qwen2 requires uniform attention windows")
        self.block_size = _positive_int(text.get("block_size", 6), "block_size")
        self.max_length = _positive_int(text.get("max_position_embeddings", 32768), "max_position_embeddings")
        self.causal_proposals = text.get("causal_attn", False)
        self.token_ids = build_token_ids(config)
        self.image_token_index = _positive_int(config.get("image_token_index", 151667), "image_token_index")
        self.vision_model = _MoonVision(config.get("vision_config", {}))
        vision_width, text_width = 4 * self.vision_model.width, text["hidden_size"]
        self.mlp1 = nn.Sequential(
            nn.LayerNorm(vision_width, eps=1e-5), nn.Linear(vision_width, text_width), nn.GELU(),
            nn.Linear(text_width, text_width),
        )
        self.eval()

    @property
    def device(self):
        return self.language_model.device

    @property
    def dtype(self):
        return self.language_model.dtype

    def load_generation_settings(self, directory):
        settings = checkpoint_config(directory, "tokenizer_config.json", optional=True) or {}
        limit = settings.get("model_max_length")
        if limit is not None:
            self.max_length = min(self.max_length, _positive_int(limit, "model_max_length"))

    def get_input_embeddings(self):
        return self.language_model.token_embedding

    def get_visual_features(self, pixel_values, image_grid_hws):
        return self.mlp1(torch.cat(self.vision_model(pixel_values, image_grid_hws)))

    def _visual_inputs(self, pixel_values, image_grid_hws, visual_features):
        if pixel_values is None and image_grid_hws is None:
            return visual_features
        if pixel_values is None or image_grid_hws is None or visual_features is not None:
            raise ValueError("Supply either projected visual_features or both pixel_values and image_grid_hws")
        return self.get_visual_features(pixel_values, image_grid_hws)

    def _proposal_mask(self, input_ids, attention_mask, cache, use_cache):
        if not self.qwen2 or input_ids.size(1) <= 1 or isinstance(attention_mask, dict):
            return attention_mask
        if input_ids[0, -1].item() != self.token_ids["default_mask_token_id"]:
            return attention_mask
        if attention_mask is not None and attention_mask.ndim == 4:
            return attention_mask
        past = 0 if cache is None else cache.get_seq_length()
        window = self.language_model.window
        mask = causal_visibility(*input_ids.shape, past, input_ids.device, window, attention_mask)
        if use_cache:
            mask = apply_cached_window(mask, self.block_size, self.causal_proposals)
        else:
            mask = apply_uncached_windows(mask, input_ids, self.token_ids["default_mask_token_id"], self.causal_proposals)
        if window is not None and isinstance(cache, _AppendCache):
            mask = mask[:, :, max(0, past - window + 1):]
        return {"sliding_attention" if window is not None else "full_attention": mask.unsqueeze(1)}

    def forward(
        self, input_ids, position_ids=None, attention_mask=None, cache=None, use_cache=False, *,
        pixel_values=None, image_grid_hws=None, visual_features=None,
    ):
        if input_ids.ndim != 2 or not input_ids.size(0) or not input_ids.size(1):
            raise ValueError("LocateAnything needs nonempty token rows")
        features = self._visual_inputs(pixel_values, image_grid_hws, visual_features)
        embeddings = None
        if features is not None:
            embeddings = StandaloneLlava.merge_features(
                self.get_input_embeddings()(input_ids), input_ids == self.image_token_index, features,
            )
        attention_mask = self._proposal_mask(input_ids, attention_mask, cache, use_cache)
        result = self.language_model(
            input_ids if embeddings is None else None, position_ids=position_ids, attention_mask=attention_mask,
            cache=cache, use_cache=use_cache, inputs_embeds=embeddings,
        )
        if self.qwen2:
            result.logits = result.logits.float()
        return result

    def continuous_dispatch(self, **kwargs):
        if self.training:
            raise ValueError("Continuous dispatch requires evaluation mode")
        dispatcher = self.language_model.continuous_dispatch(**kwargs)
        dispatcher.conditional = _ModalPrefill(self)
        return dispatcher

    @torch.inference_mode()
    def generate_tokens(
        self, input_ids, *, pixel_values=None, image_grid_hws=None, visual_features=None,
        generation_mode="hybrid", max_new_tokens=2048, max_length=None, **sampling,
    ):
        """Emit localization IDs from one unpadded prompt, retaining complete proposal blocks."""
        if input_ids.ndim != 2 or input_ids.size(0) != 1 or not input_ids.size(1):
            raise ValueError("LocateAnything localization requires one nonempty token row")
        if generation_mode not in _GENERATION_MODES:
            raise ValueError(f"LocateAnything generation_mode must be one of {_GENERATION_MODES}")
        if generation_mode != "slow" and self.block_size != 6:
            raise ValueError("LocateAnything box and point proposals require six positions")
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("LocateAnything max_new_tokens must be a nonnegative integer")
        limit = min(self.max_length, input_ids.size(1) + max_new_tokens)
        if max_length is not None:
            limit = min(limit, _positive_int(max_length, "max_length"))
        vocab = self.language_model.config["vocab"]
        if any(not 0 <= token < vocab for token in self.token_ids.values()):
            raise ValueError("LocateAnything localization special tokens must fit the vocabulary")
        current = input_ids
        features = self._visual_inputs(pixel_values, image_grid_hws, visual_features)
        cache = _LocalizationCache(len(self.language_model.layer_windows))
        propose = generation_mode != "slow"
        token_ids = self.token_ids
        stop = token_ids["im_end_token_id"]
        while current.size(1) < limit:
            seen = cache.get_seq_length()
            length = current.size(1)
            sequence = current[:, seen:]
            cache.proposal_length = self.block_size if propose else 0
            positions = torch.arange(seen, length, device=current.device)
            if propose:
                dummy = current.new_full((1, self.block_size - 1), token_ids["default_mask_token_id"])
                sequence = torch.cat((sequence, current[:, -1:], dummy), dim=-1)
                positions = torch.cat((positions, torch.arange(length - 1, length + self.block_size - 1, device=current.device)))
            logits = self(sequence, position_ids=positions[None], cache=cache, use_cache=True,
                          visual_features=features if not seen else None).logits
            count = self.block_size if propose else 1
            _, _, chosen, box = select_multi_position(
                logits[:, -count:].float(), current, token_ids, generation_mode=generation_mode, **sampling,
            )
            if propose:
                candidate = chosen[0] if not box[0].any() else box[0]
                result = handle_pattern(candidate, token_ids, generation_mode=generation_mode)
                emitted = result["tokens"]
                done = result["is_terminal"]
                propose = not result["need_switch_to_ar"]
            else:
                token = chosen.item()
                emitted = [token]
                if generation_mode == "hybrid":
                    propose = token == token_ids["box_end_token_id"]
                    coordinate = token_ids["coord_start_token_id"] <= token <= token_ids["coord_end_token_id"]
                    done = not (propose or coordinate or token == token_ids["none_token_id"])
                else:
                    done = token == stop
            current = torch.cat((current, current.new_tensor([emitted])), dim=1)
            if done:
                break
        return current[:, input_ids.size(1):]
