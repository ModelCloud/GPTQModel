# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Phi-4 multimodal decoding from prepared image tiles and mel features."""

from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import rename_checkpoint_keys
from .deepseek_vl import _MaskedSiglipEncoder
from .llama import _AppendCache
from .llava import _ImageTokenDecoder, _ModalPrefill, _ModalRequest
from .model_config import _positive_float, _positive_int, rotary_parameters
from .phi3 import _Phi3Backbone
from .phi4_audio import Phi4AudioEmbedding, audio_config


_INPUT_MODE = ContextVar("phi4_input_mode", default=0)

_ARCHITECTURES = {
    "phi4mm": "Phi4MMForCausalLM",
    "phi4_multimodal": "Phi4MultimodalForCausalLM",
}

_VISION_DEFAULTS = {
    "hidden_size": 1152, "intermediate_size": 4304, "layers_hidden": 27,
    "attention_heads": 16, "image_size": 448, "patch_size": 14,
    "channels": 3, "hidden_act": "gelu_pytorch_tanh", "layer_norm_eps": 1e-6,
    "feature_layer": -2, "image_token_id": 200010, "vision_use_head": True,
}


def _media_provided(value):
    return value is not None and (not isinstance(value, torch.Tensor) or value.numel() > 0)


def _input_mode(mode, *, images, audio):
    if mode is None:
        return int(images) + 2 * int(audio)
    if isinstance(mode, torch.Tensor):
        values = mode.flatten()
        if not values.numel() or not (values == values[0]).all():
            raise ValueError("Phi-4 requires a homogeneous input_mode batch")
        mode = values[0].item()
    mode = getattr(mode, "value", mode)
    if type(mode) is not int or mode not in (0, 1, 2, 3):
        raise ValueError("Phi-4 input_mode must be 0 (text), 1 (image), 2 (audio), or 3 (image and audio)")
    return mode


class _ModalityLinear(nn.Module):
    def __init__(self, base, adapters):
        super().__init__()
        self.base_layer = base
        self.lora_A = nn.ModuleDict({
            name: nn.Linear(base.in_features, rank, bias=False) for name, (rank, _) in adapters.items()
        })
        self.lora_B = nn.ModuleDict({
            name: nn.Linear(rank, base.out_features, bias=False) for name, (rank, _) in adapters.items()
        })
        self.scales = {name: scale for name, (_, scale) in adapters.items()}

    def forward(self, hidden):
        output = self.base_layer(hidden)
        mode = _INPUT_MODE.get()
        if mode:
            name = "speech" if mode == 2 else "vision"
            a, b = self.lora_A[name], self.lora_B[name]
            output = output + b(a(hidden.to(a.weight.dtype))).to(output.dtype) * self.scales[name]
        return output


class _ImageEmbedding(nn.Module):
    def __init__(self, config, width):
        super().__init__()
        self.crop = config["image_size"]
        self.patch = config["patch_size"]
        self.side = self.crop // self.patch
        self.feature_layer = config["feature_layer"]
        self.img_processor = _MaskedSiglipEncoder(config)
        vision_width = config["hidden_size"]
        self.glb_GN = nn.Parameter(torch.empty(1, 1, vision_width))
        self.sub_GN = nn.Parameter(torch.empty(1, 1, 1, vision_width))
        self.img_projection = nn.Sequential(nn.Linear(vision_width, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, pixels, sizes, mask):
        if (
            not isinstance(pixels, torch.Tensor) or not pixels.is_floating_point() or pixels.ndim != 5
            or pixels.shape[2:] != (self.img_processor.embeddings.patch_embedding.in_channels, self.crop, self.crop)
            or not all(pixels.shape[:2])
        ):
            raise ValueError("Phi-4 expects floating-point image tiles with shape [images, tiles, channels, crop, crop]")
        if (
            not isinstance(sizes, torch.Tensor) or sizes.shape != (pixels.size(0), 2)
            or sizes.dtype not in (torch.int32, torch.int64)
            or (sizes < self.crop).any() or (sizes % self.crop != 0).any()
        ):
            raise ValueError("Phi-4 image_sizes must describe one positive crop-aligned canvas per image")
        device = self.glb_GN.device
        pixels = pixels.to(device=device)
        if mask is None:
            mask = torch.ones((*pixels.shape[:2], self.side, self.side), dtype=torch.bool, device=device)
        elif not isinstance(mask, torch.Tensor) or mask.shape != (*pixels.shape[:2], self.side, self.side):
            raise ValueError("Phi-4 image_attention_mask must match the tile patch grid")
        else:
            mask = mask.to(device=device, dtype=torch.bool)
        groups = [(h // self.crop, w // self.crop) for h, w in sizes.tolist()]
        counts = [1 + rows * cols for rows, cols in groups]
        if max(counts) > pixels.size(1):
            raise ValueError("Phi-4 image_sizes require more tiles than are supplied")
        active = torch.arange(pixels.size(1), device=device) < torch.tensor(counts, device=device)[:, None]
        patches = self.img_processor(pixels[active], mask[active], feature_layer=self.feature_layer)
        pooled = self.side // 2
        tiles = F.avg_pool2d(patches.unflatten(1, (self.side, self.side)).permute(0, 3, 1, 2), 2)
        tiles = tiles.permute(0, 2, 3, 1)
        streams = []
        for image, (rows, cols), group in zip(mask, groups, tiles.split(counts), strict=True):
            shape = (rows, cols, pooled, pooled)
            local = group[1:].reshape(*shape, -1).transpose(1, 2).flatten(0, 1).flatten(1, 2)
            valid = image[1 : group.size(0), ::2, ::2].reshape(shape).transpose(1, 2)
            valid = valid.flatten(0, 1).flatten(1, 2)
            local = local[: int(valid[:, 0].sum()), : int(valid[0].sum())]
            streams.append(torch.cat((self.rows(local), self.glb_GN.flatten(0, 1), self.rows(group[0]))))
        return self.img_projection(torch.cat(streams)), [group.size(0) for group in streams]

    def rows(self, grid):
        return torch.cat((grid, self.sub_GN[0].expand(grid.size(0), 1, -1)), dim=1).flatten(0, 1)


_NATIVE_IMAGE_NAMES = {
    "global_img_feature_extensor": "glb_GN",
    "sub_img_feature_extensor": "sub_GN",
    "img_projection_up": "img_projection.0",
    "img_projection_down": "img_projection.2",
}
_NATIVE_AUDIO_PROJECTIONS = {
    "up_proj_for_speech": "audio_projection.speech.0",
    "down_proj_for_speech": "audio_projection.speech.2",
    "up_proj_for_vision_speech": "audio_projection.vision.0",
    "down_proj_for_vision_speech": "audio_projection.vision.2",
}
_NATIVE_AUDIO_ATTENTION = {
    "q": "linear_q",
    "k": "linear_k",
    "v": "linear_v",
    "out": "linear_out",
    "q_proj": "linear_q",
    "k_proj": "linear_k",
    "v_proj": "linear_v",
    "o_proj": "linear_out",
}
_NATIVE_AUDIO_FFN = {
    "gate_up_proj": "net.0.linear",
    "fused_gate_up": "net.0.linear",
    "down": "net.2",
    "down_proj": "net.2",
}


def _media_checkpoint_name(name, *, legacy=False):
    name = name.replace(".relative_attention_bias_layer.", ".relative_attn_bias_layer.")
    root = "model.embed_tokens_extend."
    if not name.startswith(root):
        return name
    section, *path = name.removeprefix(root).split(".")
    if not path:
        return name
    if section == "image_embed":
        if not legacy:
            path[0] = _NATIVE_IMAGE_NAMES.get(path[0], path[0])
        if path[0] == "img_processor":
            joined = ".".join(path)
            joined = (
                joined.replace(".head.self_attn.", ".head.attention.")
                .replace(".mlp.up.", ".mlp.fc1.")
                .replace(".mlp.down.", ".mlp.fc2.")
            )
            return f"{root}{section}.{joined}"
    elif section == "audio_embed":
        if not legacy:
            path[0] = _NATIVE_AUDIO_PROJECTIONS.get(path[0], path[0])
        if path[:2] == ["encoder", "encoders"] and len(path) == 6:
            if path[3] == "self_attn":
                path[4] = _NATIVE_AUDIO_ATTENTION.get(path[4], path[4])
            elif not legacy and path[3] in ("feed_forward_in", "feed_forward_out"):
                path[4] = _NATIVE_AUDIO_FFN.get(path[4], path[4])
    return root + ".".join((section, *path))


class _Phi4Cache(_AppendCache):
    input_mode = None


@dataclass
class _Phi4Request(_ModalRequest):
    input_mode: int = 0


class _Phi4Prefill(_ModalPrefill):
    context_class = _Phi4Request

    def new_context(self, values):
        values = dict(values or {})
        supplied = values.get("input_ids")
        if self.model.legacy and supplied is not None:
            values["input_ids"] = self.model.canonical_input_ids(torch.as_tensor(supplied))
        values["input_mode"] = self.model.select_input_mode(values)
        context = super().new_context(values)
        context.input_mode = values["input_mode"]
        return context

    def continuation_inputs(self, context):
        return {"input_mode": context.input_mode}

    def valid_prompt_token(self, token, vocab_size):
        return self.model.legacy and -1000000000 < token < 0

    def prepare_prompt(self, tokens, context):
        if not self.model.legacy or not any(token < 0 for token in tokens):
            return tokens
        return self.model.canonical_input_ids(torch.tensor(tokens)).tolist()


class StandalonePhi4Media(_Phi3Backbone):
    multimodal_rotary = True
    cache_class = _Phi4Cache
    processor_options = frozenset({
        "input_image_embeds", "image_pixel_values", "image_sizes", "image_attention_mask", "input_audio_embeds",
        "audio_input_features", "audio_embed_sizes", "audio_attention_mask", "input_mode",
    })

    def __init__(self, config):
        family = config.get("model_type")
        if family not in _ARCHITECTURES or config.get("architectures") not in (None, [], [_ARCHITECTURES[family]]):
            raise ValueError("Expected a Phi-4 multimodal causal checkpoint")
        self.legacy = family == "phi4mm"
        self.adapters = {}
        if self.legacy:
            for name, default_rank in (("vision", 256), ("speech", 320)):
                options = config.get(name + "_lora") or {"r": default_rank, "lora_alpha": 2 * default_rank}
                rank = _positive_int(options["r"], name + "_lora.r")
                self.adapters[name] = rank, _positive_float(options["lora_alpha"], name + "_lora.lora_alpha") / rank
        text = {
            "vocab": 200064, "hidden_size": 3072, "intermediate_size": 8192, "layers_hidden": 32,
            "attention_heads": 24 if self.legacy else 32, "key_value_heads": 8,
            "max_position_embeddings": 131072, "original_max_position_embeddings": 4096,
            "partial_rotary_factor": 0.75 if self.legacy else 1.0, "tie_word_embeddings": self.legacy,
            **config, "model_type": "phi3", "architectures": ["Phi3ForCausalLM"], "vision_config": None,
        }
        text["key_value_heads"] = text.get("key_value_heads") or text["attention_heads"]
        rope = rotary_parameters(config)
        self.rope_kind = config.get("phi4mm_rope_type") or rope.get("rope_type", rope.get("type", "default"))
        if self.legacy:
            text["rope_parameters"] = {
                key: value for key, value in rope.items() if key not in ("type", "factor", "attention_factor")
            }
            text["rope_parameters"]["rope_type"] = self.rope_kind
        self.tied_weights = text["tie_word_embeddings"]
        if self.legacy and config.get("full_attn_mod", 1) == 1:
            text["sliding_window"] = None
        super().__init__(text, fused_layers=range(text["layers_hidden"]))

        vision = _VISION_DEFAULTS | (config.get("vision_config") or {})
        self.image_token_id = vision["image_token_id"]
        self.audio_token_id = (config.get("audio_config") or {}).get("audio_token_id", config.get("audio_token_id", 200011))
        media_ids = (self.image_token_id, self.audio_token_id)
        if any(type(value) is not int or not 0 <= value < text["vocab"] for value in media_ids) or (
            self.image_token_id == self.audio_token_id
        ):
            raise ValueError("Phi-4 requires distinct image and audio token IDs in the vocabulary")
        for key in ("image_size", "patch_size", "hidden_size", "attention_heads", "layers_hidden"):
            _positive_int(vision[key], "vision_config." + key)
        if (
            vision["image_size"] % (vision["patch_size"] * 2)
            or vision.get("crop_size", vision["image_size"]) != vision["image_size"]
            or vision["hidden_size"] % vision["attention_heads"]
            or type(vision["feature_layer"]) is not int
            or not -vision["layers_hidden"] - 1 <= vision["feature_layer"] <= vision["layers_hidden"]
            or (config.get("embd_layer") or {}).get("image_embd_layer", {}).get("hd_transform_order", "sub_glb") != "sub_glb"
        ):
            raise ValueError("Phi-4 requires a valid poolable SigLIP crop grid and local-then-global tile order")
        self.model.embed_tokens_extend = nn.Module()
        self.model.embed_tokens_extend.image_embed = _ImageEmbedding(vision, text["hidden_size"])
        self.model.embed_tokens_extend.audio_embed = Phi4AudioEmbedding(audio_config(config, self.legacy), text["hidden_size"])
        self.eval()

    @staticmethod
    def checkpoint_export_key(name):
        name = name.replace(".relative_attn_bias_layer.", ".relative_attention_bias_layer.")
        return name.replace(".mlp.fused_gate_up.", ".mlp.gate_up_proj.")

    def layer_class(self, config, index, heads, kv_heads, head_dim, group):
        layer = super().layer_class(config, index, heads, kv_heads, head_dim, group)
        if self.legacy:
            for module, names in ((layer.self_attn, ("fused_qkv", "out")), (layer.mlp, ("fused_gate_up", "down"))):
                for name in names:
                    setattr(module, name, _ModalityLinear(getattr(module, name), self.adapters))
        return layer

    def last_rotary_position(self, position_ids, cache):
        if self.legacy and self.rope_kind == "longrope":
            if getattr(cache, "is_paged_dispatch_cache", False):
                starts = position_ids.new_tensor([request.position for request in cache.requests])[:, None]
                return starts + position_ids.size(1) - 1
            return (cache.get_seq_length() if cache is not None else 0) + position_ids.size(1) - 1 + position_ids.new_zeros(())
        return super().last_rotary_position(position_ids, cache)

    @classmethod
    def from_packed_index(cls, config, index):
        return cls(config)

    def normalize_checkpoint_index(self, index):
        return rename_checkpoint_keys(
            index,
            lambda name: _media_checkpoint_name(name, legacy=self.legacy),
            "Phi-4 multimodal",
        )

    @staticmethod
    def select_input_mode(inputs):
        return _input_mode(
            inputs.get("input_mode"),
            images=any(_media_provided(inputs.get(key)) for key in ("input_image_embeds", "image_pixel_values")),
            audio=any(_media_provided(inputs.get(key)) for key in ("input_audio_embeds", "audio_input_features")),
        )

    def continuous_dispatch(self, **kwargs):
        dispatcher = super().continuous_dispatch(**kwargs)
        dispatcher.conditional = _Phi4Prefill(self)
        return dispatcher

    def canonical_input_ids(self, input_ids):
        input_ids = input_ids.masked_fill((input_ids < 0) & (input_ids > -10000), self.image_token_id)
        return input_ids.masked_fill((input_ids <= -10000) & (input_ids > -1000000000), self.audio_token_id)

    def forward(
        self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=False, *,
        inputs_embeds=None, input_mode=None, image_pixel_values=None, input_image_embeds=None, image_sizes=None,
        image_attention_mask=None, audio_input_features=None, input_audio_embeds=None,
        audio_embed_sizes=None, audio_attention_mask=None,
    ):
        if image_pixel_values is not None and input_image_embeds is not None:
            raise ValueError("Provide one Phi-4 image input spelling")
        if audio_input_features is not None and input_audio_embeds is not None:
            raise ValueError("Provide one Phi-4 audio input spelling")
        images = image_pixel_values if image_pixel_values is not None else input_image_embeds
        audio = audio_input_features if audio_input_features is not None else input_audio_embeds
        images = images if _media_provided(images) else None
        audio = audio if _media_provided(audio) else None
        cached_mode = getattr(cache, "input_mode", None)
        mode = cached_mode if input_mode is None and cached_mode is not None else _input_mode(
            input_mode, images=images is not None, audio=audio is not None,
        )
        if cached_mode is not None and mode != cached_mode:
            raise ValueError("Phi-4 cannot change the adapter mode of an existing KV cache")
        if self.legacy and input_ids is not None:
            input_ids = self.canonical_input_ids(input_ids)
        if images is not None or audio is not None:
            if input_ids is None or inputs_embeds is not None or input_ids.ndim != 2:
                raise ValueError("Phi-4 prepared media require token IDs with media placeholders")
            inputs_embeds = self.media_embeddings(
                input_ids, images, image_sizes, image_attention_mask, audio, audio_embed_sizes, audio_attention_mask, mode,
            )
            input_ids = None
        mark = _INPUT_MODE.set(mode)
        try:
            output = super().forward(input_ids, position_ids, attention_mask, cache, use_cache, inputs_embeds=inputs_embeds)
        finally:
            _INPUT_MODE.reset(mark)
        if isinstance(output.cache, _Phi4Cache):
            output.cache.input_mode = mode
        return output

    def media_embeddings(self, ids, images, sizes, image_mask, audio, audio_sizes, audio_mask, mode):
        embeds = self.embed(ids)
        tower = self.model.embed_tokens_extend
        if images is not None:
            features, counts = tower.image_embed(images, sizes, image_mask)
            slots = ids == self.image_token_id
            _ImageTokenDecoder.validate_media_groups(slots, counts, "Each Phi-4 row must reserve complete image groups")
            embeds = _ImageTokenDecoder.merge_features(embeds, slots, features)
        if audio is not None:
            mixed = mode in (1, 3) if self.legacy else images is not None
            features, counts = tower.audio_embed(audio, audio_sizes, audio_mask, with_vision=mixed)
            slots = ids == self.audio_token_id
            _ImageTokenDecoder.validate_media_groups(slots, counts, "Each Phi-4 row must reserve complete audio groups")
            embeds = _ImageTokenDecoder.merge_features(embeds, slots, features, modality="audio")
        return embeds
