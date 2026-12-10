# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 3 image-conditioned generation with local and global image-block attention."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .deepseek_vl import _SiglipEncoder
from .gemma import StandaloneGemma3Text, _GemmaNorm
from .llama import _positive_int
from .llava import _ImageTokenDecoder, _ModalPrefill, _normalize_image_checkpoint_index


class _Gemma3Prefill(_ModalPrefill):
    def valid_prompt_token(self, token, vocab_size):
        return token == self.model.image_token_id or 0 <= token < vocab_size


class _Projector(nn.Module):
    def __init__(self, width, text_width, patches, tokens, eps):
        super().__init__()
        side = math.isqrt(tokens)
        if side * side != tokens or patches % side:
            raise ValueError("Gemma 3 image tokens must form a square grid dividing the vision patch grid")
        self.patches = patches
        self.kernel = patches // side
        self.mm_soft_emb_norm = _GemmaNorm(width, eps)
        self.mm_input_projection_weight = nn.Parameter(torch.empty(width, text_width))

    def forward(self, x):
        grid = x.transpose(1, 2).reshape(x.size(0), x.size(-1), self.patches, self.patches)
        patches = F.avg_pool2d(grid, self.kernel).flatten(2).transpose(1, 2)
        return self.mm_soft_emb_norm(patches) @ self.mm_input_projection_weight


def vision_block_masks(image, padding, length, cache, window, *, local_vision_only=False, groups=None):
    past = cache.get_seq_length() if cache is not None else 0
    end = past + length
    if image.ndim != 2 or image.size(1) not in (length, end):
        raise ValueError("Vision token groups must cover the input tokens or the complete attention prefix")
    if groups is not None and image.shape != groups.shape:
        raise ValueError("Vision block IDs must match the vision token mask")
    if image.size(1) < end:
        image = F.pad(image, (past, 0))
        if groups is not None:
            groups = F.pad(groups, (past, 0))
    if groups is None:
        starts = image & ~F.pad(image[:, :-1], (1, 0))
        groups = starts.long().cumsum(-1)
    same = image[:, -length:, None] & image[:, None, :] & (groups[:, -length:, None] == groups[:, None, :])
    keys = torch.arange(end, device=image.device)
    distance = keys[-length:, None] - keys[None, :]
    if padding is None:
        padding = torch.ones_like(image)
    if padding.shape != image.shape:
        raise ValueError("The padding mask must cover the attention prefix")
    causal = distance >= 0
    full = (causal if local_vision_only else same | causal) & padding[:, None, :].bool()
    masks = {"full_attention": full[:, None]}
    if window is not None:
        local = (same | causal) & (distance < window) if local_vision_only else same | (causal & (distance < window))
        first = max(0, past - window + 1)
        masks["sliding_attention"] = (local & padding[:, None, :].bool())[:, None, :, first:]
    return masks


class StandaloneGemma3(_ImageTokenDecoder):
    normalize_checkpoint_index = staticmethod(_normalize_image_checkpoint_index)
    vision_options = frozenset({"token_type_ids"})

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "gemma3" or config.get("architectures") not in (
            None,
            [],
            ["Gemma3ForConditionalGeneration"],
        ):
            raise ValueError("Expected a Gemma3ForConditionalGeneration checkpoint")
        vision = {
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "image_size": 224,
            "patch_size": 16,
            "num_channels": 3,
            "hidden_act": "gelu_pytorch_tanh",
            "layer_norm_eps": 1e-6,
            "vision_use_head": True,
        }
        vision.update(config.get("vision_config") or {})
        if vision.get("model_type", "siglip_vision_model") != "siglip_vision_model":
            raise ValueError("Gemma 3 requires a SigLIP vision encoder")
        text = {
            "model_type": "gemma3_text",
            "vocab_size": 262208,
            "hidden_size": 2304,
            "intermediate_size": 9216,
            "num_hidden_layers": 26,
            "num_attention_heads": 8,
        }
        text.update(config.get("text_config") or {})
        self.config = config.copy()
        self.tied_weights = config.get("tie_word_embeddings", True)
        text["tie_word_embeddings"] = self.tied_weights
        text["quantization_config"] = config.get("quantization_config")
        self.image_token_id = config.get("image_token_index", config.get("image_token_id", 262144))
        self.model = nn.Module()
        self.model.vision_tower = _SiglipEncoder(vision)
        tokens = _positive_int(config.get("mm_tokens_per_image", 256), "mm_tokens_per_image")
        self.model.multi_modal_projector = _Projector(
            vision["hidden_size"],
            text["hidden_size"],
            vision["image_size"] // vision["patch_size"],
            tokens,
            vision["layer_norm_eps"],
        )
        self._attach_decoder(text, StandaloneGemma3Text)
        self.window = text.get("sliding_window", 4096)

    def get_image_features(self, pixel_values):
        return self.model.multi_modal_projector(self.model.vision_tower(pixel_values))

    def forward(
        self,
        input_ids,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        pixel_values=None,
        token_type_ids=None,
    ):
        if token_type_ids is not None and not isinstance(attention_mask, dict):
            if token_type_ids.size(0) != input_ids.size(0):
                raise ValueError("Gemma 3 token_type_ids must match the input batch")
            attention_mask = vision_block_masks(
                token_type_ids == 1, attention_mask, input_ids.size(1), cache, self.window
            )
        safe_ids = (
            input_ids.masked_fill(input_ids == self.image_token_id, 0)
            if self.image_token_id >= self.get_input_embeddings().num_embeddings
            else input_ids
        )
        embeddings = self.get_input_embeddings()(safe_ids)
        if pixel_values is not None:
            features = self.get_image_features(pixel_values)
            mask = input_ids == self.image_token_id
            if mask.sum().item() != features.size(0) * features.size(1):
                raise ValueError("Gemma 3 image placeholder count does not match the projected image tokens")
            embeddings = embeddings.masked_scatter(mask.unsqueeze(-1), features.to(embeddings))
        return self._text_forward(
            inputs_embeds=embeddings,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            use_cache=use_cache,
        )

    def continuous_dispatch(self, **kwargs):
        dispatcher = super().continuous_dispatch(**kwargs)
        dispatcher.conditional = _Gemma3Prefill(self)
        return dispatcher
