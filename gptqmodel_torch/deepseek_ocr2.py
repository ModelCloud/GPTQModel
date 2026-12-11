# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone DeepSeek-OCR2 decoding from normalized global and local views."""

import pcre
import torch
from torch import nn

from .checkpoint import rename_checkpoint_keys
from .deepseek import _DeepseekLayer, _fp32_router_keys, _RoutedMLP
from .got_ocr2 import _PatchTower
from .llama import StandaloneQwen2, _Attention, _positive_int, _StandaloneDecoder, _UnpaddedCausalMask
from .llava import _ImageTokenDecoder
from .mixtral import normalize_expert_index
from .ocr_config import _subconfig, deepseek_ocr2_text_config, ocr_sam_config


_LANGUAGE_LAYERS = "model.language_model.layers"
_SAM = "model.vision_tower.sam_encoder"
_TOWER = "model.vision_tower"
_ALIASES = {
    "model.sam_model.patch_embed.proj.": f"{_SAM}.patch_embed.projection.",
    "model.sam_model.pos_embed": f"{_SAM}.pos_embed",
    "model.sam_model.neck.0.": f"{_SAM}.neck.conv1.",
    "model.sam_model.neck.1.": f"{_SAM}.neck.input_layernorm.",
    "model.sam_model.neck.2.": f"{_SAM}.neck.conv2.",
    "model.sam_model.neck.3.": f"{_SAM}.neck.post_attention_layernorm.",
    "model.sam_model.net_2.": f"{_SAM}.proj.conv1.",
    "model.sam_model.net_3.": f"{_SAM}.proj.conv2.",
    "model.qwen2_model.model.model.": f"{_TOWER}.vision_encoder.",
    "model.qwen2_model.query_768.": f"{_TOWER}.query_768_resolution.",
    "model.qwen2_model.query_1024.": f"{_TOWER}.query_1024_resolution.",
    "model.projector.layers.": "model.multi_modal_projector.",
    "model.view_seperator": "model.view_separator",
    "model.token_embedding.": "model.language_model.token_embedding.",
    "model.layers.": f"{_LANGUAGE_LAYERS}.",
    "model.norm.": "model.language_model.norm.",
}


def _checkpoint_key(name):
    block = pcre.match(r"model\.sam_model\.blocks\.(\d+)\.([^.]+)\.", name)
    if block is not None:
        layer, child = block.groups()
        child = {"input_layernorm": "input_layernorm", "post_attention_layernorm": "post_attention_layernorm"}.get(child, child)
        return f"{_SAM}.layers.{layer}.{child}." + name[block.end():]
    # Stock Transformers DeepseekOcr2 registers the SAM encoder directly under
    # ``vision_tower.sam_encoder`` with the upstream ``attn``/``layer_norm``
    # spelling; the runtime uses ``self_attn`` and the decoder norm names.
    stock_block = pcre.match(
        rf"(?P<prefix>{pcre.escape(_SAM)})\.layers\.(?P<layer>\d+)\.(?P<child>[^.]+)\.", name,
    )
    if stock_block is not None:
        tail = name[stock_block.end():]
        child = {
            "attn": "self_attn",
            "layer_norm1": "input_layernorm",
            "layer_norm2": "post_attention_layernorm",
        }.get(stock_block["child"], stock_block["child"])
        if stock_block["child"] == "attn" and tail.startswith("qkv."):
            tail = "fused_qkv." + tail[len("qkv."):]
        return f"{stock_block['prefix']}.layers.{stock_block['layer']}.{child}.{tail}"
    stock_neck = pcre.match(rf"(?P<prefix>{pcre.escape(_SAM)}\.neck)\.layer_norm([12])\.", name)
    if stock_neck is not None:
        child = "input_layernorm" if stock_neck[2] == "1" else "post_attention_layernorm"
        return f"{stock_neck['prefix']}.{child}." + name[stock_neck.end():]
    for source, target in _ALIASES.items():
        if name == source or (source.endswith(".") and name.startswith(source)):
            return target + name[len(source):]
    return name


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
        sam = ocr_sam_config(config.get("sam_config"), "deepseek_ocr2_sam_vision_model", "DeepSeek-OCR2")
        encoder = {
            "hidden_size": 896, "intermediate_size": 4864, "layers_hidden": 24,
            "attention_heads": 14, "key_value_heads": 2, "vocab": 1, "rope_theta": 1000000.0,
            **_subconfig(config.get("encoder_config"), "deepseek_ocr2_encoder"), "model_type": "qwen2",
        }
        channels = sam.get("downsample_channels", (512, 896))
        if (
            not isinstance(channels, (list, tuple)) or len(channels) != 2 or channels[-1] != encoder["hidden_size"]
            or sam["image_size"] != 64 * sam["patch_size"] or encoder.get("sliding_window") is not None
        ):
            raise ValueError("DeepSeek-OCR2 requires matching vision widths and 64-by-64 and 48-by-48 patch grids")
        self.global_shape = (sam["channels"], sam["image_size"], sam["image_size"])
        self.local_shape = (sam["channels"], 48 * sam["patch_size"], 48 * sam["patch_size"])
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
        text = deepseek_ocr2_text_config(config, legacy)
        self.image_token_id = config.get("image_token_id", 128815)
        if type(self.image_token_id) is not int or not 0 <= self.image_token_id < text["vocab"]:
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
        sizes = (tower.global_tokens + tower.local_tokens * count + 1 for count in counts)
        self.validate_media_groups(slots, sizes,
                                   "Each DeepSeek-OCR2 text row must reserve a complete placeholder group per image")
        features = self._project_views(pixel_values, pixel_values_local, counts)
        return self.merge_features(self.get_input_embeddings()(input_ids), slots, torch.cat(features))
