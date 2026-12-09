# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-VL2 generation from prepared global and local image tiles."""

import re

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import rename_checkpoint_keys
from .deepseek import StandaloneDeepseekV2, _DeepseekV2Layer, _fp32_router_keys, _RoutedMLP
from .llava import _ImageTokenDecoder, _VisionAttention, _VisionLayer, _VisionMLP
from .mixtral import normalize_expert_index
from .model_config import _positive_float, _positive_int


class _TileAttention(_VisionAttention):
    output_projection_name = "proj"

    def __init__(self, config):
        super().__init__(config, fused_qkv=True)


class _TileBlock(_VisionLayer):
    attention_class = _TileAttention


class _TileEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, patch = config["width"], config["patch_size"]
        self.image_size = config["image_size"]
        self.patch_side = self.image_size // patch
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, width, patch, stride=patch)
        self.pos_embed = nn.Parameter(torch.empty(1, self.patch_side**2, width))
        block = {
            "hidden_size": width, "num_attention_heads": config["heads"],
            "intermediate_size": int(width * config["mlp_ratio"]),
            "layer_norm_eps": 1e-6, "hidden_act": "gelu_pytorch_tanh",
        }
        self.blocks = nn.Sequential(*(_TileBlock(block) for _ in range(config["layers"])))
        self.norm = nn.LayerNorm(width, eps=block["layer_norm_eps"])
        if config["global_pool"] == "map":
            # Published weights include the SigLIP pooling head. The visual
            # projector consumes the full grid before that head.
            self.attn_pool = nn.Module()
            self.attn_pool.latent = nn.Parameter(torch.empty(1, 1, width))
            self.attn_pool.q = nn.Linear(width, width)
            self.attn_pool.kv = nn.Linear(width, width * 2)
            self.attn_pool.proj = nn.Linear(width, width)
            self.attn_pool.norm = nn.LayerNorm(width, eps=block["layer_norm_eps"])
            self.attn_pool.mlp = _VisionMLP(block)

    def forward(self, pixels):
        conv = self.patch_embed.proj
        patches = conv(pixels.to(conv.weight)).flatten(2).transpose(1, 2)
        return self.norm(self.blocks(patches + self.pos_embed))


class _TileProjector(nn.Module):
    def __init__(self, vision_width, text_width, config):
        super().__init__()
        self.ratio = config["downsample_ratio"]
        inner = text_width * config["mlp_ratio"]
        layers = [nn.Linear(vision_width * self.ratio**2, inner)]
        for _ in range(config["depth"] - 2):
            layers.extend((nn.GELU(), nn.Linear(inner, inner)))
        layers.extend((nn.GELU(), nn.Linear(inner, text_width)))
        self.layers = nn.Sequential(*layers)

    def forward(self, patches, side):
        grid = patches.unflatten(1, (side, side)).permute(0, 3, 1, 2)
        padding = -side % self.ratio
        merged = F.pixel_unshuffle(F.pad(grid, (0, padding, 0, padding)), self.ratio)
        return self.layers(merged.permute(0, 2, 3, 1))


def _tower_settings(config, text_width):
    vision = {
        "image_size": 384, "patch_size": 16, "layers": 24, "heads": 16, "width": 1024,
        "mlp_ratio": 4.0, "ignore_head": True, "class_token": False, "global_pool": "map",
        **(config.get("vision_config") or {}),
    }
    for key in ("image_size", "patch_size", "layers", "heads", "width"):
        _positive_int(vision[key], f"vision_config.{key}")
    _positive_float(vision["mlp_ratio"], "vision_config.mlp_ratio")
    if (
        vision["patch_size"] > vision["image_size"] or vision["width"] % vision["heads"]
        or int(vision["width"] * vision["mlp_ratio"]) < 1 or vision["class_token"]
        or not vision["ignore_head"] or vision["global_pool"] not in ("", "map")
        or vision.get("model_type", "vision") != "vision"
    ):
        raise ValueError("DeepSeek-VL2 requires a patch grid without a class token")
    projector = {
        "downsample_ratio": 2, "depth": 2, "mlp_ratio": 1, "input_dim": vision["width"],
        "n_embed": text_width, **(config.get("projector_config") or {}),
    }
    for key in ("downsample_ratio", "depth", "mlp_ratio"):
        _positive_int(projector[key], f"projector_config.{key}")
    if (
        projector["input_dim"] != vision["width"] or projector["n_embed"] != text_width
        or projector["depth"] < 2 or projector.get("token_pooling", False)
        or projector.get("model_type", "mlp_projector") != "mlp_projector"
        or projector.get("projector_type", "downsample_mlp_gelu") != "downsample_mlp_gelu"
    ):
        raise ValueError("DeepSeek-VL2 requires a downsampling projector matching both towers")
    return vision, projector


_VISION_BLOCK_KEY = re.compile(r"(vision\.blocks\.\d+\.)(attn|norm1|norm2)\.")


def _canonical_name(name):
    return _VISION_BLOCK_KEY.sub(
        lambda match: match[1] + {"attn": "self_attn", "norm1": "layer_norm1", "norm2": "layer_norm2"}[match[2]] + ".",
        name,
        count=1,
    )


class _VLExperts(_RoutedMLP):
    wide_expert_sum = True


class _VLTextLayer(_DeepseekV2Layer):
    routed_mlp_class = _VLExperts


class _VLText(StandaloneDeepseekV2):
    layer_class = _VLTextLayer


class StandaloneDeepseekVLV2(_ImageTokenDecoder):
    vision_options = frozenset({"images", "images_seq_mask", "images_spatial_crop"})
    tied_embedding_key = activation_dtype_key = "language.model.embed_tokens.weight"
    tied_head_key = "language.lm_head.weight"

    def __init__(self, config):
        super().__init__()
        text = config.get("language_config")
        if (
            config.get("model_type") != "deepseek_vl_v2" or not isinstance(text, dict)
            or config.get("architectures") not in (None, [], ["DeepseekVLV2ForCausalLM"])
            or text.get("model_type", "deepseek_v2") != "deepseek_v2" or text.get("rm_head", False)
            or config.get("tile_tag", "2D") != "2D" or config.get("global_view_pos", "head") not in ("head", "tail")
        ):
            raise ValueError("Expected a DeepSeek-VL2 checkpoint with global and local tile grids")
        self.config = dict(config)
        self.global_first = config.get("global_view_pos", "head") == "head"
        self.tied_weights = text.get("tie_word_embeddings", False)
        width = _positive_int(text.get("hidden_size"), "language_config.hidden_size")
        vision, projector = _tower_settings(config, width)
        self.vision = _TileEncoder(vision)
        self.projector = _TileProjector(vision["width"], width, projector)
        self.image_newline = nn.Parameter(torch.empty(width))
        self.view_seperator = nn.Parameter(torch.empty(width))
        self.language = _VLText({
            "vocab_size": 102400, "num_hidden_layers": 30, "num_attention_heads": 32, "num_key_value_heads": 32,
            **text, "model_type": "deepseek_v2", "quantization_config": config.get("quantization_config"),
        })
        self._text_forward = self.language.forward
        self._text_dispatch = self.language.continuous_dispatch
        self.keep_in_fp32 = _fp32_router_keys(self, layers="language.model.layers")
        self.eval()

    def get_input_embeddings(self):
        return self.language.token_embedding

    @property
    def calibration_decoder(self):
        return self.language

    def normalize_checkpoint_index(self, index):
        index = rename_checkpoint_keys(index, _canonical_name, "DeepSeek-VL2")
        text = self.language.config
        return normalize_expert_index(
            index, text["n_routed_experts"], text["hidden_size"], text["moe_intermediate_size"], "DeepSeek-VL2",
            layers="language.model.layers",
        )

    def _image_sequence(self, tiles, across, down):
        side, width = tiles.shape[-2:]
        local = tiles[1:].reshape(down, across, side, side, width).transpose(1, 2)
        local = local.reshape(down * side, across * side, width)

        def rows(grid):
            return torch.cat((grid, self.image_newline.expand(grid.size(0), 1, -1)), dim=1).flatten(0, 1)

        global_rows, local_rows = rows(tiles[0]), rows(local)
        first, last = (global_rows, local_rows) if self.global_first else (local_rows, global_rows)
        return torch.cat((first, self.view_seperator.unsqueeze(0), last))

    def media_embeddings(
        self, input_ids, pixel_values, *, images=None, images_seq_mask=None, images_spatial_crop=None,
    ):
        if images is not None:
            if pixel_values is not None:
                raise ValueError("Provide one DeepSeek-VL2 tile tensor")
            pixel_values = images
        if pixel_values is None and images_seq_mask is None and images_spatial_crop is None:
            return None
        size = self.vision.image_size
        if (
            input_ids.ndim != 2 or not isinstance(pixel_values, torch.Tensor) or pixel_values.ndim != 5
            or not pixel_values.is_floating_point() or pixel_values.shape[0] != input_ids.shape[0]
            or pixel_values.shape[2:] != (3, size, size)
            or not isinstance(images_spatial_crop, torch.Tensor) or images_spatial_crop.ndim != 3
            or images_spatial_crop.size(0) != input_ids.size(0) or images_spatial_crop.size(2) != 2
            or images_spatial_crop.dtype not in (torch.int32, torch.int64)
            or not isinstance(images_seq_mask, torch.Tensor) or images_seq_mask.shape != input_ids.shape
            or images_seq_mask.dtype != torch.bool
        ):
            raise ValueError("DeepSeek-VL2 expects padded image tiles, crop sizes, and an image-token mask")
        grids = []
        for row in images_spatial_crop.tolist():
            active = []
            for across, down in row:
                if across == down == 0:
                    continue
                if across <= 0 or down <= 0:
                    raise ValueError("DeepSeek-VL2 crop sizes must be positive pairs or zero padding")
                active.append((across, down))
            grids.append(active)
        counts = [sum(1 + across * down for across, down in row) for row in grids]
        if any(count > pixel_values.size(1) for count in counts):
            raise ValueError("DeepSeek-VL2 crop grid exceeds the supplied image tiles")
        if not any(counts):
            if images_seq_mask.any():
                raise ValueError("DeepSeek-VL2 image mask requires at least one image")
            return None
        pixels = torch.cat([row[:count] for row, count in zip(pixel_values, counts)])
        tiles = self.projector(self.vision(pixels), self.vision.patch_side)
        embeds = self.get_input_embeddings()(input_ids)
        projected = []
        offset = 0
        for row, mask in zip(grids, images_seq_mask):
            features = []
            for across, down in row:
                stop = offset + 1 + across * down
                features.append(self._image_sequence(tiles[offset:stop], across, down))
                offset = stop
            features = torch.cat(features) if features else embeds.new_empty((0, embeds.size(-1)))
            if features.size(0) != int(mask.sum()):
                raise ValueError("DeepSeek-VL2 image mask must match the projected tiles for each prompt")
            projected.append(features)
        return self.merge_features(embeds, images_seq_mask, torch.cat(projected))
