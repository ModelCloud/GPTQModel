# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone HunyuanOCR from prepared image patches and a packed text decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import rename_checkpoint_keys
from .hunyuan import StandaloneHunyuan
from .llama import _positive_float, _positive_int, _RMSNorm, _UnpaddedCausalMask
from .llava import _activation, _ImageTokenDecoder, _VisionAttention, _VisionLayer
from .nn import select_rotary_axes
from .qwen2_vl import _MultimodalPositions, _VisualPrefill


def _checkpoint_key(name):
    for prefix in ("vit.", "model.vit.", "model.vision_tower."):
        if name.startswith(prefix):
            key = name[len(prefix):]
            if key.startswith("layers."):
                key = key.replace(".input_layernorm.", ".layer_norm1.")
                key = key.replace(".post_attention_layernorm.", ".layer_norm2.")
                key = key.replace(".mlp.dense_h_to_4h.", ".mlp.fc1.")
                key = key.replace(".mlp.dense_4h_to_h.", ".mlp.fc2.")
            elif key.startswith("perceive."):
                key = "patch_merger." + key.removeprefix("perceive.")
                key = key.replace(".proj.0.", ".proj_conv.").replace(".proj.2.", ".proj_out.")
            return "model.vision_tower." + key
    if name.startswith(("model.layers.", "model.norm.", "model.embed_tokens.")):
        return "model.language_model." + name.removeprefix("model.")
    return name


def _text_config(config):
    source = config.get("text_config")
    if source is None:
        source = config
    elif not isinstance(source, dict) or source.get("model_type", "hunyuan_vl_text") != "hunyuan_vl_text":
        raise ValueError("Expected a HunyuanOCR text configuration")
    text = {
        "hidden_size": 1024, "intermediate_size": 3584, "num_hidden_layers": 24,
        "num_attention_heads": 16, "num_key_value_heads": 8,
        "rms_norm_eps": 1e-5, "hidden_act": "silu", "use_qk_norm": True, **source,
        "model_type": "hunyuan_v1_dense", "architectures": None,
        "quantization_config": config.get("quantization_config"),
    }
    if source.get("num_experts", 1) != 1 or source.get("is_encoder_decoder", False):
        raise ValueError("HunyuanOCR requires a dense causal language model")
    for alias, key, default in (("attention_head_dim", "head_dim", 128), ("org_vocab_size", "vocab_size", 120818)):
        if alias in source and key in source and source[alias] != source[key]:
            raise ValueError(f"Conflicting HunyuanOCR text aliases {alias} and {key}")
        text[key] = source.get(key, source.get(alias, default))
    rope = source.get("rope_parameters") or source.get("rope_scaling")
    if not isinstance(rope, dict):
        raise ValueError("HunyuanOCR requires four-axis rotary settings")
    rope = rope.copy()
    section = rope.pop("xdrope_section", None)
    if section is not None and rope.get("mrope_section", section) != section:
        raise ValueError("Conflicting HunyuanOCR rotary sections")
    section = rope.pop("mrope_section", section)
    if (
        not isinstance(section, (list, tuple)) or len(section) != 4
        or any(type(width) is not int or width <= 0 for width in section) or 2 * sum(section) != text["head_dim"]
    ):
        raise ValueError("HunyuanOCR rotary sections must partition half of the text head into four axes")
    kind = rope.pop("type", "default")
    kind = rope.get("rope_type", kind)
    if kind == "xdrope":
        kind = "dynamic"
    text["rope_parameters"] = {**rope, "rope_type": kind}
    return text, tuple(section)


def _vision_config(config, text_width):
    if not isinstance(config, dict) or config.get("model_type", "hunyuan_vl_vision") != "hunyuan_vl_vision":
        raise ValueError("Expected a HunyuanOCR vision configuration")
    vision = {
        "hidden_size": 1152, "intermediate_size": 4304, "num_hidden_layers": 27,
        "num_attention_heads": 16, "num_channels": 3, "patch_size": 16, "max_image_size": 2048,
        "max_vit_seq_len": 65536, "spatial_merge_size": 2, "interpolate_mode": "bilinear", "hidden_act": "gelu",
        "layer_norm_eps": config.get("rms_norm_eps", 1e-5), **config,
    }
    for key in (
        "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "num_channels",
        "patch_size", "max_image_size", "max_vit_seq_len", "spatial_merge_size",
    ):
        _positive_int(vision[key], f"vision_config.{key}")
    _positive_float(vision["layer_norm_eps"], "vision_config.layer_norm_eps")
    if (
        vision["max_image_size"] % vision["patch_size"] or vision["hidden_size"] % vision["num_attention_heads"]
        or vision.get("temporal_patch_size", 1) != 1 or vision.get("cat_extra_token", 1) != 1
        or vision.get("add_patchemb_bias", True) is not True
        or vision["interpolate_mode"] not in ("bilinear", "bicubic")
        or vision.get("text_hidden_size", text_width) != text_width
        or vision.get("out_hidden_size", text_width) != text_width
        or vision.get("num_key_value_heads", vision["num_attention_heads"]) != vision["num_attention_heads"]
    ):
        raise ValueError("Unsupported HunyuanOCR vision geometry")
    return vision


class _HunyuanText(_UnpaddedCausalMask, _MultimodalPositions, StandaloneHunyuan):
    rotary_axes = 4

    @staticmethod
    def select_axes(table, sections):
        return select_rotary_axes(table, tuple(2 * width for width in sections))

    def __init__(self, config):
        config = config.copy()
        self.sections = config.pop("rotary_sections")
        super().__init__(config)

    def rotary_embeddings_for_step(self, position_ids, dtype, cache):
        if position_ids.ndim == 3:
            return self.rotary_embeddings(position_ids, dtype)
        return super().rotary_embeddings_for_step(position_ids, dtype, cache)


class _OcrVisionAttention(_VisionAttention):
    output_projection_name = "o_proj"


class _OcrVisionLayer(_VisionLayer):
    attention_class = _OcrVisionAttention


class _OcrPatchEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch = config["patch_size"]
        self.channels = config["num_channels"]
        self.side = config["max_image_size"] // self.patch
        self.interpolation = config["interpolate_mode"]
        width = config["hidden_size"]
        self.patch_embedding = nn.Conv2d(self.channels, width, self.patch, stride=self.patch)
        self.position_embedding = nn.Embedding(self.side ** 2 + 1, width)

    def forward(self, pixels, height, width):
        pixels = pixels.reshape(-1, self.channels, self.patch, self.patch)
        hidden = self.patch_embedding(pixels.to(self.patch_embedding.weight)).flatten(1)
        table = self.position_embedding.weight[1:].T.reshape(1, hidden.size(-1), self.side, self.side)
        position = F.interpolate(table.float(), (height, width), mode=self.interpolation, align_corners=False)
        return hidden.unsqueeze(0) + position.flatten(2).transpose(1, 2).to(hidden.dtype)


class _OcrPatchMerger(nn.Module):
    def __init__(self, config, text_width):
        super().__init__()
        width, merge, epsilon = config["hidden_size"], config["spatial_merge_size"], config["layer_norm_eps"]
        self.before_rms = _RMSNorm(width, epsilon)
        self.proj_conv = nn.Conv2d(width, 2 * width, merge, stride=merge)
        self.proj_out = nn.Conv2d(2 * width, 4 * width, 1)
        self.mlp = nn.Linear(4 * width, text_width)
        self.image_newline = nn.Parameter(torch.zeros(4 * width))
        self.image_begin = nn.Parameter(torch.zeros(text_width))
        self.image_end = nn.Parameter(torch.zeros(text_width))
        # Retain the publisher's separator tensor for checkpoint round trips.
        self.image_sep = nn.Parameter(torch.zeros(text_width))
        self.after_rms = _RMSNorm(text_width, epsilon)
        self.activate = _activation(config["hidden_act"])

    def forward(self, hidden, height, width):
        grid = self.before_rms(hidden).transpose(1, 2).unflatten(-1, (height, width))
        grid = self.proj_out(self.activate(self.proj_conv(grid))).movedim(1, -1)
        newline = self.image_newline.expand(1, grid.size(1), 1, -1)
        rows = torch.cat((grid, newline), dim=2).flatten(1, 2)
        return self.after_rms(torch.cat((self.image_begin[None], self.mlp(rows)[0], self.image_end[None])))


class _OcrVision(nn.Module):
    def __init__(self, config, text_width):
        super().__init__()
        self.embeddings = _OcrPatchEmbeddings(config)
        self.layers = nn.ModuleList(_OcrVisionLayer(config) for _ in range(config["num_hidden_layers"]))
        self.patch_merger = _OcrPatchMerger(config, text_width)
        self.merge = config["spatial_merge_size"]
        self.max_patches = config["max_vit_seq_len"]
        self.patch_width = config["num_channels"] * config["patch_size"] ** 2

    def image_grids(self, pixels, patch_grids):
        if not isinstance(pixels, torch.Tensor) or pixels.ndim != 2 or pixels.size(1) != self.patch_width:
            raise ValueError(f"HunyuanOCR pixel_values must have shape [patches, {self.patch_width}]")
        if (
            not isinstance(patch_grids, torch.Tensor) or patch_grids.ndim != 2 or patch_grids.size(1) != 3
            or not patch_grids.size(0) or patch_grids.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("HunyuanOCR image_grid_thw must be a nonempty integer tensor with three columns")
        grids = []
        for frames, height, width in patch_grids.tolist():
            if (
                frames != 1 or min(height, width) < self.merge or height % self.merge or width % self.merge
                or height * width > self.max_patches
            ):
                raise ValueError("HunyuanOCR image grids must contain one frame with whole spatial merge blocks")
            grids.append((height, width))
        if sum(height * width for height, width in grids) != pixels.size(0):
            raise ValueError("HunyuanOCR image grids must account for every pixel patch")
        return grids

    def forward(self, pixels, grids):
        segments = pixels.split([height * width for height, width in grids])
        result = []
        for segment, (height, width) in zip(segments, grids, strict=True):
            hidden = self.embeddings(segment, height, width)
            for layer in self.layers:
                hidden = layer(hidden)
            result.append(self.patch_merger(hidden, height, width))
        return result


class StandaloneHunyuanVL(_ImageTokenDecoder):
    """HunyuanOCR image-conditioned generation with four-axis rotary positions."""

    vision_options = frozenset({"image_grid_thw", "mm_token_type_ids"})
    prefill_class = _VisualPrefill

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "hunyuan_vl" or config.get("architectures") not in (
            None, [], ["HunYuanVLForConditionalGeneration"],
        ):
            raise ValueError("Expected a HunYuanVLForConditionalGeneration checkpoint")
        text, sections = _text_config(config)
        text["rotary_sections"] = sections
        self.tied_weights = config.get("tie_word_embeddings", text.get("tie_word_embeddings", True))
        text["tie_word_embeddings"] = self.tied_weights
        self.config = dict(config)
        self.image_token_id = config.get("image_token_id", 120120)
        vocab = _positive_int(text["vocab_size"], "text_config.vocab_size")
        if type(self.image_token_id) is not int or not 0 <= self.image_token_id < vocab:
            raise ValueError("HunyuanOCR image token ID must be within the decoder vocabulary")
        self.model = nn.Module()
        self.model.vision_tower = _OcrVision(_vision_config(config.get("vision_config"), text["hidden_size"]), text["hidden_size"])
        self._attach_decoder(text, _HunyuanText)

    def normalize_checkpoint_index(self, index):
        return rename_checkpoint_keys(index, _checkpoint_key, "HunyuanOCR")

    def get_image_features(self, pixel_values, image_grid_thw):
        tower = self.model.vision_tower
        return tower(pixel_values, tower.image_grids(pixel_values, image_grid_thw))

    def _media_positions(self, slots, grids, positions):
        merge = self.model.vision_tower.merge
        positions = positions.unsqueeze(0).expand(4, -1, -1).clone()
        image_index = 0
        for row, tokens in enumerate(slots):
            boundaries = F.pad(tokens.to(torch.int8), (1, 1)).diff().nonzero().flatten().tolist()
            for start, stop in zip(boundaries[::2], boundaries[1::2], strict=True):
                if image_index >= len(grids):
                    raise ValueError("HunyuanOCR needs one image grid per placeholder span")
                height, width = (size // merge for size in grids[image_index])
                if stop - start != height * (width + 1) + 2:
                    raise ValueError("HunyuanOCR placeholder span must include image rows, newlines and boundaries")
                y, x = torch.meshgrid(
                    torch.arange(height, device=slots.device), torch.arange(width + 1, device=slots.device), indexing="ij",
                )
                interior = slice(start + 1, stop - 1)
                positions[1, row, interior] = x.flatten()
                positions[2, row, interior] = y.flatten()
                positions[3, row, interior] = image_index
                image_index += 1
        if image_index != len(grids):
            raise ValueError("HunyuanOCR needs one image grid per placeholder span")
        return positions

    def forward(
        self, input_ids, position_ids=None, attention_mask=None, cache=None, use_cache=False, *,
        pixel_values=None, image_grid_thw=None, mm_token_type_ids=None,
    ):
        if input_ids.ndim != 2 or not input_ids.numel():
            raise ValueError("input_ids must have nonempty shape [batch, sequence]")
        if mm_token_type_ids is not None and (
            not isinstance(mm_token_type_ids, torch.Tensor) or mm_token_type_ids.shape != input_ids.shape
            or not torch.equal(mm_token_type_ids, (input_ids == self.image_token_id).to(mm_token_type_ids))
        ):
            raise ValueError("HunyuanOCR mm_token_type_ids must identify the image placeholder tokens")
        if (pixel_values is None) != (image_grid_thw is None):
            raise ValueError("HunyuanOCR pixel_values and image_grid_thw must be supplied together")
        if pixel_values is None:
            if position_ids is None and attention_mask is not None and attention_mask.ndim == 2:
                valid = attention_mask.bool()
                position_ids = (valid.long().cumsum(-1) - 1).masked_fill(~valid, 0)[:, -input_ids.size(1):]
            return self._text_forward(input_ids, position_ids, attention_mask, cache, use_cache)
        if cache is not None and cache.get_seq_length():
            raise ValueError("HunyuanOCR image inputs must be supplied during prefill")
        tower = self.model.vision_tower
        grids = tower.image_grids(pixel_values, image_grid_thw)
        slots = input_ids == self.image_token_id
        if attention_mask is None:
            valid = torch.ones_like(slots)
        elif attention_mask.shape == input_ids.shape:
            valid = attention_mask.bool()
        else:
            raise ValueError("HunyuanOCR image prefill requires a 2-D mask matching input_ids")
        if (slots & ~valid).any():
            raise ValueError("HunyuanOCR image placeholders cannot occur in padding")
        positions = self._media_positions(slots, grids, (valid.long().cumsum(-1) - 1).masked_fill(~valid, 0))
        embeds = self.merge_features(self.get_input_embeddings()(input_ids), slots, torch.cat(tower(pixel_values, grids)))
        return self._text_forward(
            inputs_embeds=embeds, position_ids=positions if position_ids is None else position_ids,
            attention_mask=attention_mask, cache=cache, use_cache=use_cache,
        )
