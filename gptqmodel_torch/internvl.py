# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Tiled InternViT vision encoders with packed Qwen decoders."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .llama import _positive_int, _RMSNorm, decoder_class
from .llava import (
    _ImageTokenDecoder,
    _normalize_image_checkpoint_index,
    _pair,
    _Projector,
    _VisionAttention,
    _VisionMLP,
)
from .vision_patches import merge_square_patches


def _patch_tokens(pixels, conv, cls_token, positions, grid):
    if pixels.ndim != 4 or pixels.size(1) != conv.in_channels or pixels.size(0) == 0:
        raise ValueError("InternVL pixel_values must contain [tiles, channels, height, width]")
    size = pixels.shape[-2:]
    if size[0] != size[1] or any(h < p or h % p for h, p in zip(size, conv.kernel_size, strict=True)):
        raise ValueError("InternVL tiles must be square and divisible by the patch size")
    patches = conv(pixels.to(conv.weight))
    x = torch.cat((cls_token.expand(patches.size(0), -1, -1), patches.flatten(2).transpose(1, 2)), dim=1)
    if positions is not None and patches.shape[-2:] != grid:
        resized = positions[:, 1:].unflatten(1, grid).permute(0, 3, 1, 2)
        resized = F.interpolate(resized.float(), size=patches.shape[-2:], mode="bicubic", align_corners=False)
        positions = torch.cat((positions[:, :1], resized.to(x.dtype).flatten(2).transpose(1, 2)), dim=1)
    return x if positions is None else x + positions


class _PatchEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.image_size = config["image_size"]
        self.patch_size = config["patch_size"]
        width = config["hidden_size"]
        self.grid = tuple(size // patch for size, patch in zip(self.image_size, self.patch_size, strict=True))
        self.cls_token = nn.Parameter(torch.empty(1, 1, width))
        self.position_embeddings = (
            nn.Parameter(torch.empty(1, math.prod(self.grid) + 1, width))
            if config["use_absolute_position_embeddings"] else None
        )
        self.patch_embeddings = nn.Module()
        self.patch_embeddings.projection = nn.Conv2d(
            config["channels"], width, self.patch_size, stride=self.patch_size,
        )

    def forward(self, pixels):
        return _patch_tokens(pixels, self.patch_embeddings.projection, self.cls_token, self.position_embeddings, self.grid)


class _InternVLAttention(_VisionAttention):
    output_projection_name = "projection_layer"

    def __init__(self, config, *, fused_qkv=False):
        super().__init__(config, qkv_bias=config["attention_bias"], fused_qkv=fused_qkv)
        if config["use_qk_norm"]:
            eps = config.get("qk_norm_eps", config["layer_norm_eps"])
            self.q_norm = _RMSNorm(config["hidden_size"], eps)
            self.k_norm = _RMSNorm(config["hidden_size"], eps)
        else:
            self.q_norm = nn.Identity()
            self.k_norm = nn.Identity()

    def project_qkv(self, tokens):
        q, k, v = super().project_qkv(tokens)
        return self.q_norm(q), self.k_norm(k), v


def _vision_layer_norm(config):
    norm = nn.LayerNorm if config["norm_type"] == "layer_norm" else _RMSNorm
    return norm(config["hidden_size"], eps=config["layer_norm_eps"])


def _vision_residual(x, scale, norm, branch):
    return x + scale * branch(norm(x))


class _VisionLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config["hidden_size"]
        self.self_attn = _InternVLAttention(config)
        self.layernorm_before = _vision_layer_norm(config)
        self.mlp = _VisionMLP(config)
        self.layernorm_after = _vision_layer_norm(config)
        self.lambda_1 = nn.Parameter(torch.empty(width))
        self.lambda_2 = nn.Parameter(torch.empty(width))

    def forward(self, x):
        x = _vision_residual(x, self.lambda_1, self.layernorm_before, self.self_attn)
        return _vision_residual(x, self.lambda_2, self.layernorm_after, self.mlp)


def _select_vision_patches(embeddings, layers, pixels, index):
    depth = len(layers)
    if type(index) is not int or not -depth - 1 <= index <= depth:
        raise ValueError("The selected vision feature layer is outside the InternVL encoder")
    x = embeddings(pixels)
    for layer in layers[: index % (depth + 1)]:
        x = layer(x)
    return x[:, 1:]


class _InternVLVision(nn.Module):
    def __init__(self, config, *, normalize_final=False):
        super().__init__()
        self.embeddings = _PatchEmbeddings(config)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(_VisionLayer(config) for _ in range(config["layers_hidden"]))
        self.normalize_final = normalize_final
        self.has_layernorm = not config["use_mean_pooling"]
        if self.has_layernorm:
            self.layernorm = nn.LayerNorm(config["hidden_size"], eps=config["layer_norm_eps"])

    def forward(self, pixels, index):
        patches = _select_vision_patches(self.embeddings, self.encoder.layer, pixels, index)
        if self.normalize_final and index == -1 and self.has_layernorm:
            patches = self.layernorm(patches)
        return patches


class _InternVLProjector(_Projector):
    def __init__(self, in_features, width, activation):
        super().__init__(in_features, width, True, activation)
        self.layer_norm = nn.LayerNorm(in_features)

    def forward(self, features):
        return super().forward(self.layer_norm(features))


def _internvl_vision_config(vision_config):
    vision = {
        "image_size": 448, "patch_size": 14, "channels": 3, "hidden_size": 1024, "intermediate_size": 4096,
        "attention_heads": 16, "layers_hidden": 24, "attention_bias": True, "hidden_act": "gelu",
        "layer_norm_eps": 1e-6, "norm_type": "layer_norm", "use_absolute_position_embeddings": True,
        "use_mean_pooling": True, "use_qk_norm": False, **vision_config,
    }
    if vision["norm_type"] not in ("layer_norm", "rms_norm"):
        raise ValueError("Unsupported InternVL vision norm_type")
    for key in ("hidden_size", "intermediate_size", "attention_heads", "layers_hidden", "channels"):
        _positive_int(vision[key], f"vision {key}")
    for key in ("image_size", "patch_size"):
        pair = vision[key] = _pair(vision[key])
        if pair[0] != pair[1]:
            raise ValueError("InternVL requires square checkpoint tiles and patches")
    return vision


def _internvl_merge_size(vision, ratio, force_image_size=None):
    if type(ratio) not in (float, int) or not math.isfinite(ratio) or not 0 < ratio <= 1:
        raise ValueError("InternVL downsample_ratio must be the reciprocal of a positive integer")
    merge = round(1 / ratio)
    if not math.isclose(merge * ratio, 1):
        raise ValueError("InternVL downsample_ratio must be the reciprocal of a positive integer")
    tile = vision["image_size"][0] if force_image_size is None else _positive_int(force_image_size, "force_image_size")
    patch = vision["patch_size"][0]
    if vision["image_size"][0] % patch or tile % (patch * merge):
        raise ValueError("InternVL tile size must align with the patch merger")
    return merge, (tile // (patch * merge)) ** 2


class StandaloneInternVL(_ImageTokenDecoder):
    family = "internvl"
    architecture = "InternVLForConditionalGeneration"
    text_families = ("qwen2", "qwen3")
    vision_defaults = {}
    normalize_final_vision = False
    vision_options = frozenset({"vision_feature_layer"})
    normalize_checkpoint_index = staticmethod(_normalize_image_checkpoint_index)

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None, [], [self.architecture],
        ):
            raise ValueError(f"Expected {self.architecture}")
        self.config = config.copy()
        vision_family = f"{self.family}_vision"
        vision = _internvl_vision_config({
            "model_type": vision_family, **self.vision_defaults, **(config.get("vision_config") or {}),
        })
        text = {"model_type": self.text_families[0], **(config.get("text_config") or {})}
        if (
            text["model_type"] not in self.text_families or vision["model_type"] != vision_family
            or vision.get("use_mask_token")
            or config.get("vision_feature_select_strategy", "default") != "default"
        ):
            raise ValueError(f"Expected the {self.family} patch tower and a supported Qwen text decoder")
        ratio = config.get("downsample_ratio", 0.5)
        self.spatial_merge, expected_tokens = _internvl_merge_size(vision, ratio)
        if config.get("image_seq_length", expected_tokens) != expected_tokens:
            raise ValueError("InternVL image_seq_length must match the configured tile and patch geometry")
        vocab = _positive_int(text.get("vocab"), "text vocab_size")
        self.image_token_id = config.get("image_token_id", 151667)
        if type(self.image_token_id) is not int or not 0 <= self.image_token_id < vocab:
            raise ValueError("InternVL image_token_id must identify a token in the text vocabulary")
        self.vision_feature_layer = config.get("vision_feature_layer", -1)
        self.tied_weights = config.get("tie_word_embeddings", text.get("tie_word_embeddings", False))
        text.update(tie_word_embeddings=self.tied_weights, quantization_config=config.get("quantization_config"))
        self.model = nn.Module()
        self.model.vision_tower = _InternVLVision(vision, normalize_final=self.normalize_final_vision)
        self.model.multi_modal_projector = _InternVLProjector(
            vision["hidden_size"] * self.spatial_merge**2,
            _positive_int(text.get("hidden_size"), "text hidden_size"),
            config.get("projector_hidden_act", "gelu"),
        )
        self._attach_decoder(text, decoder_class(text))

    def get_image_features(self, pixel_values, vision_feature_layer=None):
        layer = self.vision_feature_layer if vision_feature_layer is None else vision_feature_layer
        hidden = self.model.vision_tower(pixel_values, layer)
        return self.model.multi_modal_projector(merge_square_patches(hidden, self.spatial_merge))


class StandaloneInternS1(StandaloneInternVL):
    """Intern-S1 Mini and MoE with image and video tiles in prompt order."""

    family = "interns1"
    architecture = "InternS1ForConditionalGeneration"
    text_families = ("qwen3", "qwen3_moe")
    vision_defaults = {"attention_bias": False, "qk_norm_eps": 1e-6}
    normalize_final_vision = True
