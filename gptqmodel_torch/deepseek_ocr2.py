# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone DeepSeek-OCR2 decoding from normalized global and local views."""

import re
from itertools import accumulate

import torch
from torch import nn

from .checkpoint import rename_checkpoint_keys
from .deepseek import _DeepseekLayer, _fp32_router_keys, _RoutedMLP
from .deepseek_config import _validate_groups, expert_layer_config
from .got_ocr2 import _PatchTower
from .got_ocr2 import _vision_config as _sam_config
from .llama import StandaloneQwen2, _Attention, _positive_int, _StandaloneDecoder, _UnpaddedCausalMask
from .llava import _ImageTokenDecoder
from .mixtral import normalize_expert_index


_LANGUAGE_LAYERS = "model.language_model.layers"
_SAM = "model.vision_tower.sam_encoder"
_TOWER = "model.vision_tower"
_ALIASES = {
    "model.sam_model.patch_embed.proj.": f"{_SAM}.patch_embed.projection.",
    "model.sam_model.pos_embed": f"{_SAM}.pos_embed",
    "model.sam_model.neck.0.": f"{_SAM}.neck.conv1.",
    "model.sam_model.neck.1.": f"{_SAM}.neck.layer_norm1.",
    "model.sam_model.neck.2.": f"{_SAM}.neck.conv2.",
    "model.sam_model.neck.3.": f"{_SAM}.neck.layer_norm2.",
    "model.sam_model.net_2.": f"{_SAM}.proj.conv1.",
    "model.sam_model.net_3.": f"{_SAM}.proj.conv2.",
    "model.qwen2_model.model.model.": f"{_TOWER}.vision_encoder.",
    "model.qwen2_model.query_768.": f"{_TOWER}.query_768_resolution.",
    "model.qwen2_model.query_1024.": f"{_TOWER}.query_1024_resolution.",
    "model.projector.layers.": "model.multi_modal_projector.",
    "model.view_seperator": "model.view_separator",
    "model.embed_tokens.": "model.language_model.embed_tokens.",
    "model.layers.": f"{_LANGUAGE_LAYERS}.",
    "model.norm.": "model.language_model.norm.",
}


def _checkpoint_key(name):
    block = re.match(r"model\.sam_model\.blocks\.(\d+)\.([^.]+)\.", name)
    if block is not None:
        layer, child = block.groups()
        child = {"norm1": "layer_norm1", "norm2": "layer_norm2"}.get(child, child)
        return f"{_SAM}.layers.{layer}.{child}." + name[block.end():]
    for source, target in _ALIASES.items():
        if name == source or (source.endswith(".") and name.startswith(source)):
            return target + name[len(source):]
    return name


def _subconfig(value, model_type):
    if value is None:
        return {}
    if not isinstance(value, dict) or value.get("model_type", model_type) != model_type:
        raise ValueError(f"Expected a {model_type} configuration")
    return value


def _legacy_text(config):
    language = config.get("language_config")
    vision = config.get("vision_config")
    projector = config.get("projector_config")
    if (
        not isinstance(language, dict) or language.get("use_mla") is not False
        or not isinstance(vision, dict) or vision.get("model_name") != "deepencoderv2"
        or vision.get("image_size") != 1024
        or not isinstance(projector, dict) or projector.get("projector_type") != "linear"
        or projector.get("input_dim") != 896 or projector.get("n_embed") != language.get("hidden_size")
        or config.get("use_mla", False) is not False
    ):
        raise ValueError("Unsupported legacy DeepSeek-OCR2 configuration")
    # The publisher repeats several language fields at the root. A conflict
    # would be ambiguous because the original class consumes both layouts.
    if any(key in config and config[key] != value for key, value in language.items() if key not in (
        "architectures", "auto_map", "model_type",
    )):
        raise ValueError("Conflicting legacy DeepSeek-OCR2 text settings")
    return {key: value for key, value in language.items() if key not in ("architectures", "auto_map", "model_type")}


def _text_config(config, legacy):
    source = _legacy_text(config) if legacy else _subconfig(config.get("text_config"), "deepseek_ocr2_text")
    settings = {
        "hidden_size": 1280, "vocab_size": 129280, "intermediate_size": 6848,
        "num_attention_heads": 10, "num_hidden_layers": 12, "num_key_value_heads": 10,
        "rope_theta": 10000.0, "first_k_dense_replace": 1, "moe_intermediate_size": 896,
        "n_routed_experts": 64, "n_shared_experts": 2, "num_experts_per_tok": 6,
        "n_group": 1, "topk_group": 1, "topk_method": "greedy", "routed_scaling_factor": 1.0,
        **source, "model_type": "deepseek_ocr2_text", "norm_topk_prob": False,
        "quantization_config": config.get("quantization_config"),
    }
    if (
        config.get("tie_word_embeddings", False) or source.get("tie_word_embeddings", False)
        or source.get("attention_bias", False) or source.get("mlp_bias", False)
        or source.get("sliding_window") is not None or source.get("norm_topk_prob", False)
        or source.get("use_mla", False) or source.get("scoring_func", "softmax") != "softmax"
        or settings["topk_method"] not in ("greedy", "group_limited_greedy")
    ):
        raise ValueError("Unsupported DeepSeek-OCR2 text attention or routing settings")
    for key in ("n_routed_experts", "moe_intermediate_size", "n_shared_experts"):
        _positive_int(settings[key], f"text_config.{key}")
    _validate_groups(settings, v2=True)
    settings = expert_layer_config(settings)
    schedule = settings["mlp_layer_types"]
    if len(schedule) != settings["num_hidden_layers"] or any(kind not in ("dense", "sparse") for kind in schedule):
        raise ValueError("Invalid DeepSeek-OCR2 MLP layer schedule")
    return settings


class _OcrExpertMLP(_RoutedMLP):
    softmax_routing = True


class _OcrTextLayer(_DeepseekLayer):
    attention_class = _Attention
    routed_mlp_class = _OcrExpertMLP


class _OcrText(_UnpaddedCausalMask, _StandaloneDecoder):
    family = "deepseek_ocr2_text"
    layer_class = _OcrTextLayer


class _OcrVisionEncoder(StandaloneQwen2):
    backbone_only = True
    dense_projections = True
    accepts_input_ids = False


class _OcrSamTower(_PatchTower):
    def __init__(self, config, channels):
        super().__init__(config)
        self.proj = nn.Module()
        self.proj.conv1 = nn.Conv2d(
            config["output_channels"], _positive_int(channels[0], "downsample_channels[0]"),
            3, stride=2, padding=1, bias=False,
        )
        self.proj.conv2 = nn.Conv2d(channels[0], _positive_int(channels[1], "downsample_channels[1]"),
                                   3, stride=2, padding=1, bias=False)

    def project(self, pixels):
        return self.proj.conv2(self.proj.conv1(self(pixels)))


def _count_local_views(value, image_count, local_count, family):
    counts = value.tolist() if isinstance(value, torch.Tensor) else value
    if counts is None and local_count == 0:
        return (0,) * image_count
    if (
        not isinstance(counts, (list, tuple)) or len(counts) != image_count
        or any(type(count) is not int or count < 0 for count in counts) or sum(counts) != local_count
    ):
        raise ValueError(f"{family} num_local_patches must count every local view for each global image")
    return counts


class _OcrVision(nn.Module):
    global_tokens = 16 ** 2
    local_tokens = 12 ** 2

    def __init__(self, config):
        super().__init__()
        sam = _sam_config(config.get("sam_config"), "deepseek_ocr2_sam_vision_model", "DeepSeek-OCR2")
        encoder = {
            "hidden_size": 896, "intermediate_size": 4864, "num_hidden_layers": 24,
            "num_attention_heads": 14, "num_key_value_heads": 2, "vocab_size": 1, "rope_theta": 1000000.0,
            **_subconfig(config.get("encoder_config"), "deepseek_ocr2_encoder"), "model_type": "qwen2",
        }
        channels = sam.get("downsample_channels", (512, 896))
        if (
            not isinstance(channels, (list, tuple)) or len(channels) != 2 or channels[-1] != encoder["hidden_size"]
            or sam["image_size"] != 64 * sam["patch_size"] or encoder.get("sliding_window") is not None
        ):
            raise ValueError("DeepSeek-OCR2 requires matching vision widths and 64-by-64 and 48-by-48 patch grids")
        self.global_shape = (sam["num_channels"], sam["image_size"], sam["image_size"])
        self.local_shape = (sam["num_channels"], 48 * sam["patch_size"], 48 * sam["patch_size"])
        self.sam_encoder = _OcrSamTower(sam, channels)
        self.vision_encoder = _OcrVisionEncoder(encoder)
        self.query_1024_resolution = nn.Embedding(self.global_tokens, channels[-1])
        self.query_768_resolution = nn.Embedding(self.local_tokens, channels[-1])

    def forward(self, pixels, *, local):
        features = self.sam_encoder.project(pixels).flatten(2).transpose(1, 2)
        queries = (self.query_768_resolution if local else self.query_1024_resolution).weight
        stream = torch.cat((features, queries.expand(features.size(0), -1, -1)), dim=1)
        patches = features.size(1)
        index = torch.arange(stream.size(1), device=stream.device)
        mask = (index < patches) | (index[None, :] <= index[:, None])
        return self.vision_encoder(inputs_embeds=stream, attention_mask=mask[None, None]).last_hidden_state[:, patches:]


class StandaloneDeepseekOcr2(_ImageTokenDecoder):
    """Decode prepared OCR2 views with a packed grouped-query MoE language model."""

    vision_options = frozenset({"pixel_values_local", "num_local_patches"})
    tied_weights = False

    def __init__(self, config):
        super().__init__()
        architecture = config.get("architectures")
        legacy = architecture == ["DeepseekOCR2ForCausalLM"]
        if config.get("model_type") != "deepseek_ocr2" or not (
            legacy or architecture in (None, [], ["DeepseekOcr2ForConditionalGeneration"])
        ):
            raise ValueError("Expected a DeepSeek-OCR2 checkpoint")
        self.config = dict(config)
        text = _text_config(config, legacy)
        self.image_token_id = config.get("image_token_id", 128815)
        if type(self.image_token_id) is not int or not 0 <= self.image_token_id < text["vocab_size"]:
            raise ValueError("DeepSeek-OCR2 image token ID must be within the decoder vocabulary")
        vision = {} if legacy else _subconfig(config.get("vision_config"), "deepseek_ocr2_vision")
        self.model = nn.Module()
        self.model.vision_tower = _OcrVision(vision)
        vision_width = self.model.vision_tower.query_1024_resolution.embedding_dim
        self.model.multi_modal_projector = nn.Linear(vision_width, text["hidden_size"])
        self.model.view_separator = nn.Parameter(torch.zeros(text["hidden_size"]))
        self._attach_decoder(text, _OcrText)
        self.keep_in_fp32 = _fp32_router_keys(self, layers=_LANGUAGE_LAYERS)
        self._experts = text["n_routed_experts"], text["hidden_size"], text["moe_intermediate_size"]

    def normalize_checkpoint_index(self, index):
        index = rename_checkpoint_keys(index, _checkpoint_key, "DeepSeek-OCR2")
        return normalize_expert_index(index, *self._experts, "DeepSeek-OCR2", layers=_LANGUAGE_LAYERS)

    @staticmethod
    def _check_pixels(pixels, shape, name):
        if not isinstance(pixels, torch.Tensor) or pixels.ndim != 4 or tuple(pixels.shape[1:]) != shape:
            raise ValueError(f"DeepSeek-OCR2 {name} must have shape [images, {shape}]")

    def _view_counts(self, pixel_values, pixel_values_local, num_local_patches):
        tower = self.model.vision_tower
        self._check_pixels(pixel_values, tower.global_shape, "pixel_values")
        image_count = pixel_values.size(0)
        if not image_count:
            raise ValueError("DeepSeek-OCR2 requires at least one global image")
        if pixel_values_local is not None:
            self._check_pixels(pixel_values_local, tower.local_shape, "pixel_values_local")
        local_count = 0 if pixel_values_local is None else pixel_values_local.size(0)
        return _count_local_views(num_local_patches, image_count, local_count, "DeepSeek-OCR2")

    def _project_views(self, global_pixels, local_pixels, counts):
        tower = self.model.vision_tower
        projector = self.model.multi_modal_projector
        separator = self.model.view_separator.unsqueeze(0)
        offset = 0
        groups = []
        for global_view, count in zip(global_pixels.split(1), counts, strict=True):
            parts = []
            if count:
                local_views = local_pixels.narrow(0, offset, count).split(1)
                parts.extend(projector(tower(view, local=True))[0] for view in local_views)
            offset += count
            parts += [projector(tower(global_view, local=False))[0], separator]
            groups.append(torch.cat(parts))
        return groups

    def get_image_features(self, pixel_values, pixel_values_local=None, num_local_patches=None):
        counts = self._view_counts(pixel_values, pixel_values_local, num_local_patches)
        return self._project_views(pixel_values, pixel_values_local, counts)

    def media_embeddings(self, input_ids, pixel_values, *, pixel_values_local=None, num_local_patches=None):
        if pixel_values is None:
            if pixel_values_local is not None or num_local_patches is not None:
                raise ValueError("DeepSeek-OCR2 local views require global pixel_values")
            return None
        if input_ids.ndim != 2 or not input_ids.numel():
            raise ValueError("input_ids must have nonempty shape [batch, sequence]")
        counts = self._view_counts(pixel_values, pixel_values_local, num_local_patches)
        slots = input_ids == self.image_token_id
        tower = self.model.vision_tower
        group_ends = set(accumulate(tower.global_tokens + tower.local_tokens * count + 1 for count in counts))
        row_ends = slots.sum(-1).cumsum(0).tolist()
        if row_ends[-1] != max(group_ends) or not (group_ends | {0}).issuperset(row_ends):
            raise ValueError("Each DeepSeek-OCR2 text row must reserve a complete placeholder group per image")
        features = self._project_views(pixel_values, pixel_values_local, counts)
        return self.merge_features(self.get_input_embeddings()(input_ids), slots, torch.cat(features))
