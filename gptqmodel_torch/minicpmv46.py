# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-V 4.6 vision patches and the standalone Qwen3.5 language decoder."""

import math

import torch
from torch import nn

from .deepseek_vl import _SiglipEncoder
from .llama import _positive_int
from .llava import _activation, _ImageTokenDecoder, _pair, _VisionAttention
from .qwen_hybrid import StandaloneQwenHybrid
from .vision_patches import pack_image_tiles, patch_windows


def _downsample_grid(grid, window):
    return tuple(size // step for size, step in zip(grid, window))


class _WindowMerger(nn.Module):
    def __init__(self, config, window):
        super().__init__()
        channels = config["hidden_size"]
        area = math.prod(window)
        self.window = window
        self.self_attn = _VisionAttention(config)
        self.input_layernorm = nn.LayerNorm(channels, eps=config["layer_norm_eps"])
        self.pre_norm = nn.LayerNorm(channels * area, eps=config["layer_norm_eps"])
        self.linear_1 = nn.Linear(channels * area, config["intermediate_size"] * area)
        self.linear_2 = nn.Linear(config["intermediate_size"] * area, channels)
        self.activation = _activation(config["hidden_act"])

    def forward(self, features, grid):
        blocks = patch_windows(features, grid, self.window)
        attended = blocks + self.self_attn(self.input_layernorm(blocks))
        hidden = self.linear_1(self.pre_norm(attended.flatten(1)))
        return self.linear_2(self.activation(hidden)) + attended.mean(1)


class _VisionTower(_SiglipEncoder):
    def __init__(self, config, insert_layer):
        super().__init__(dict(config, vision_use_head=False))
        self.insert_layer = insert_layer
        self.window = _pair(config.get("window_kernel_size", 2))
        self.vit_merger = _WindowMerger(config, self.window)
        self.position_grid = _downsample_grid(self.size, self.embeddings.patch_embedding.kernel_size)

    def encode_packed(self, pixels, grids, use_window_merger):
        patch = self.embeddings.patch_embedding
        if (
            pixels.ndim != 4 or pixels.size(0) != 1 or pixels.size(1) != patch.in_channels
            or any(size < step or size % step for size, step in zip(pixels.shape[-2:], patch.kernel_size))
        ):
            raise ValueError("Expected one packed MiniCPM-V pixel tensor with complete patches")
        lengths = [math.prod(grid) for grid in grids]
        if math.prod(_downsample_grid(pixels.shape[-2:], patch.kernel_size)) != sum(lengths):
            raise ValueError("The packed pixels must match the supplied target grids")
        tokens = patch(pixels.to(dtype=patch.weight.dtype)).flatten(2).transpose(1, 2)[0]
        outputs = []
        base_rows, base_columns = self.position_grid
        for features, grid in zip(tokens.split(lengths), grids, strict=True):
            rows, columns = grid
            y = torch.arange(rows, device=tokens.device) * base_rows // rows
            x = torch.arange(columns, device=tokens.device) * base_columns // columns
            positions = (y[:, None] * base_columns + x).flatten()
            features = features + self.embeddings.position_embedding(positions)
            for i, layer in enumerate(self.encoder.layers):
                features = layer(features.unsqueeze(0))[0]
                if use_window_merger and i == self.insert_layer:
                    features = self.vit_merger(features, grid)
                    grid = _downsample_grid(grid, self.window)
            outputs.append((self.post_attention_layernorm(features), grid))
        return outputs


class _Projection(nn.Module):
    def __init__(self, width, output):
        super().__init__()
        self.pre_norm = nn.LayerNorm(width, eps=1e-6)
        self.linear_1 = nn.Linear(width, width)
        self.linear_2 = nn.Linear(width, output)

    def forward(self, x):
        return self.linear_2(torch.nn.functional.gelu(self.linear_1(self.pre_norm(x))))


class _MediaMerger(nn.Module):
    def __init__(self, width, output, window, count):
        super().__init__()
        self.window = window
        area = math.prod(window)
        self.mlp = nn.ModuleList(_Projection(width * area, output if i == count - 1 else width) for i in range(count))

    def forward(self, features, grid):
        for projection in self.mlp:
            features = projection(patch_windows(features, grid, self.window).flatten(1))
            grid = _downsample_grid(grid, self.window)
        return features


class StandaloneMiniCPMV46(_ImageTokenDecoder):
    vision_options = frozenset({"target_sizes", "pixel_values_videos", "target_sizes_videos", "downsample_mode"})

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "minicpmv4_6" or config.get("architectures") not in (
            None, [], ["MiniCPMV4_6ForConditionalGeneration"],
        ):
            raise ValueError("Expected MiniCPMV4_6ForConditionalGeneration")
        self.config = config
        self.image_token_id = config.get("image_token_id", 248056)
        self.video_token_id = config.get("video_token_id", 248057)
        self.tied_weights = bool(config.get("tie_word_embeddings", True))
        self.downsample_mode = config.get("downsample_mode", "16x")
        text = dict(config["text_config"], tie_word_embeddings=self.tied_weights,
                    quantization_config=config.get("quantization_config"))
        if text.get("model_type") != "qwen3_5_text" or self.image_token_id == self.video_token_id:
            raise ValueError("MiniCPM-V 4.6 requires Qwen3.5 text and distinct media token IDs")
        if any(type(token) is not int or not 0 <= token < text["vocab"]
               for token in (self.image_token_id, self.video_token_id)):
            raise ValueError("MiniCPM-V image and video token IDs must be inside the vocabulary")
        vision = dict(config["vision_config"])
        depth = _positive_int(vision["layers_hidden"], "vision num_hidden_layers")
        insert = config.get("insert_layer_id", vision.get("insert_layer_id", 6))
        if self.downsample_mode not in ("4x", "16x") or type(insert) is not int or not 0 <= insert < depth:
            raise ValueError("Invalid MiniCPM-V vision downsampling configuration")
        self.model = nn.Module()
        self.model.vision_tower = _VisionTower(vision, insert)
        self.model.merger = _MediaMerger(
            vision["hidden_size"], text["hidden_size"], _pair(config.get("merge_kernel_size", 2)),
            _positive_int(config.get("merger_times", 1), "merger_times"),
        )
        self._attach_decoder(text, StandaloneQwenHybrid)

    def prepare_tiles(self, tiles):
        """Prepare already resized and normalized CHW image tiles or video canvases."""
        patch = self.model.vision_tower.embeddings.patch_embedding.kernel_size
        pixels, grids = pack_image_tiles(tiles, patch)
        return {"pixel_values": pixels, "target_sizes": grids}

    def get_image_features(self, pixel_values, target_sizes, downsample_mode=None):
        mode = self.downsample_mode if downsample_mode is None else downsample_mode
        if mode not in ("4x", "16x"):
            raise ValueError("MiniCPM-V downsample_mode must be '4x' or '16x'")
        if (
            not isinstance(target_sizes, torch.Tensor) or target_sizes.ndim != 2
            or target_sizes.size(1) != 2 or not target_sizes.size(0)
            or target_sizes.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("MiniCPM-V target_sizes must contain integer patch grids shaped [tiles, 2]")
        grids = target_sizes.tolist()
        use_windows = mode == "16x"
        tower, merger = self.model.vision_tower, self.model.merger
        factors = tuple(window * step ** len(merger.mlp) for window, step in
                        zip(tower.window if use_windows else (1, 1), merger.window))
        if any(size < factor or size % factor for grid in grids for size, factor in zip(grid, factors)):
            raise ValueError("MiniCPM-V target grids must be divisible by the selected merge windows")
        encoded = tower.encode_packed(pixel_values, grids, use_windows)
        return torch.cat([merger(features, grid) for features, grid in encoded])

    def media_embeddings(
        self, input_ids, pixel_values, *, target_sizes=None, pixel_values_videos=None,
        target_sizes_videos=None, downsample_mode=None,
    ):
        media = (("image", self.image_token_id, pixel_values, target_sizes),
                 ("video", self.video_token_id, pixel_values_videos, target_sizes_videos))
        if any((pixels is None) != (grids is None) for _, _, pixels, grids in media):
            raise ValueError("Supply MiniCPM-V pixels and the corresponding target grids together")
        if all(pixels is None for _, _, pixels, _ in media):
            return None
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        embeds = self.get_input_embeddings()(input_ids)
        for modality, token, pixels, grids in media:
            if pixels is not None:
                features = self.get_image_features(pixels, grids, downsample_mode)
                embeds = self.merge_features(embeds, input_ids == token, features, modality=modality)
        return embeds
