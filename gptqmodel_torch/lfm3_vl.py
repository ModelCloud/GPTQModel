# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LiquidAI's image and video tower with the standalone LFM3 language decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .attention import repeat_kv, split_heads
from .checkpoint import rename_checkpoint_keys
from .lfm3 import StandaloneLfm3
from .llama import _W1W3W2MLP, _positive_float, _positive_int, _RMSNorm
from .llava import _ImageTokenDecoder, _normalize_image_checkpoint_index
from .nn import apply_rotary
from .qwen2_vl import _vision_grid, _vision_rotary


_VISION_ALIASES = (
    (".patchifier.", ".patch_embed."),
    (".self_attn.q_layernorm.", ".self_attn.q_norm."),
    (".self_attn.k_layernorm.", ".self_attn.k_norm."),
)


def _block_order(grid, merge):
    frames, rows, columns, width = grid.shape
    return grid.reshape(frames, rows // merge, merge, columns // merge, merge, width).transpose(2, 3)


class _SpatialConv(nn.Module):
    def __init__(self, width, kernel, merge):
        super().__init__()
        self.merge = merge
        self.in_proj = nn.Linear(width, 3 * width, bias=False)
        self.spatial_conv = nn.Conv2d(width, width, kernel, padding=kernel // 2, groups=width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)

    def forward(self, x, grids, positions):
        scale, gate, values = self.in_proj(x).chunk(3, dim=-1)
        width = values.size(-1)
        merge = self.merge
        convolved = []
        for patches, (frames, rows, columns) in zip((values * scale).split([t * h * w for t, h, w in grids]), grids):
            blocks = patches.reshape(frames, rows // merge, columns // merge, merge, merge, width)
            raster = blocks.transpose(2, 3).reshape(frames, rows, columns, width)
            out = self.spatial_conv(raster.movedim(-1, 1)).movedim(1, -1)
            convolved.append(_block_order(out, merge).reshape(-1, width))
        return self.out_proj(gate * torch.cat(convolved))


class _SpatialAttention(nn.Module):
    def __init__(self, width, heads, kv_heads, eps):
        super().__init__()
        self.head_dim = width // heads
        self.repeats = heads // kv_heads
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(width, kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)
        self.q_norm = _RMSNorm(self.head_dim, eps)
        self.k_norm = _RMSNorm(self.head_dim, eps)

    def forward(self, x, grids, positions):
        sizes = [rows * columns for frames, rows, columns in grids for _ in range(frames)]
        q = self.q_norm(split_heads(self.q_proj(x), self.head_dim))
        k = self.k_norm(split_heads(self.k_proj(x), self.head_dim))
        v = split_heads(self.v_proj(x), self.head_dim)
        parts = [
            states.transpose(0, 1).unsqueeze(0).split(sizes, dim=2)
            for states in (apply_rotary(q, *positions).to(q.dtype), apply_rotary(k, *positions).to(k.dtype), v)
        ]
        contexts = [
            F.scaled_dot_product_attention(q, repeat_kv(k, self.repeats), repeat_kv(v, self.repeats))
            for q, k, v in zip(*parts, strict=True)
        ]
        return self.out_proj(torch.cat(contexts, dim=2).transpose(1, 2).reshape_as(x))


class _VisionLayer(nn.Module):
    def __init__(self, config, kind, merge, kernel):
        super().__init__()
        width, eps = config["hidden_size"], config.get("norm_eps", 1e-5)
        self.operator = "conv" if kind == "conv" else "self_attn"
        op = _SpatialConv(width, kernel, merge) if kind == "conv" else _SpatialAttention(
            width, config["num_attention_heads"], config["num_key_value_heads"], eps,
        )
        self.add_module(self.operator, op)
        self.operator_norm = _RMSNorm(width, eps)
        self.ffn_norm = _RMSNorm(width, eps)
        self.feed_forward = _W1W3W2MLP(config, None, linear=nn.Linear)

    def forward(self, x, grids, positions):
        x = x + getattr(self, self.operator)(self.operator_norm(x), grids, positions)
        return x + self.feed_forward(self.ffn_norm(x))


class _VisionTower(nn.Module):
    def __init__(self, config, *, rotary_fp32=False):
        super().__init__()
        width = _positive_int(config.get("hidden_size", 1024), "vision hidden_size")
        heads = _positive_int(config.get("num_attention_heads", 16), "vision num_attention_heads")
        kv_heads = _positive_int(config.get("num_key_value_heads", 8), "vision num_key_value_heads")
        self.merge = _positive_int(config.get("spatial_merge_size", 2), "vision spatial_merge_size")
        self.head_dim = width // heads
        self.rotary_fp32 = rotary_fp32
        if width % (4 * heads) or heads % kv_heads:
            raise ValueError("LFM3-VL vision attention requires a head width divisible by four and complete KV groups")
        kernel = _positive_int(config.get("conv_kernel_size", 3), "vision conv_kernel_size")
        if kernel % 2 == 0:
            raise ValueError("LFM3-VL spatial convolution requires an odd kernel size")
        count = _positive_int(config.get("num_hidden_layers", 14), "vision num_hidden_layers")
        schedule = config.get("layer_types")
        if schedule is None:
            schedule = ["conv" if i < 2 or i % 2 else "full_attention" for i in range(count)]
        if not isinstance(schedule, list) or len(schedule) != count or set(schedule) - {"conv", "full_attention"}:
            raise ValueError("LFM3-VL requires one vision convolution or attention type per layer")
        rope = config.get("rope_parameters") or {}
        if rope.get("rope_type", "axial") != "axial":
            raise ValueError("LFM3-VL vision requires axial rotary embeddings")
        self.theta = _positive_float(rope.get("rope_theta", 1e6), "vision rope_theta")
        self.width = width
        patch = _positive_int(config.get("patch_size", 16), "vision patch_size")
        temporal = _positive_int(config.get("temporal_patch_size", 2), "vision temporal_patch_size")
        channels = _positive_int(config.get("in_channels", 3), "vision in_channels")
        self.patch_embed = nn.Linear(channels * patch**2 * temporal, width, bias=False)
        self.embedding_norm = _RMSNorm(width, config.get("norm_eps", 1e-5))
        config = {"intermediate_size": 2560, **config, "hidden_size": width,
                  "num_attention_heads": heads, "num_key_value_heads": kv_heads}
        self.layers = nn.ModuleList(_VisionLayer(config, kind, self.merge, kernel) for kind in schedule)

    def forward(self, pixels, grid_thw):
        if grid_thw is None or grid_thw.dtype not in (torch.int16, torch.int32, torch.int64):
            raise ValueError("LFM3-VL grid metadata needs integral [frames, height, width] rows")
        patches = list(_vision_grid(grid_thw, self.merge, self.patch_embed.weight.device))
        grids = [(t, h, w) for t, h, w, _ in patches]
        if pixels.shape != (sum(t * h * w for t, h, w in grids), self.patch_embed.in_features):
            raise ValueError("LFM3-VL patch rows do not match the media grids or patch dimensions")
        x = self.embedding_norm(self.patch_embed(pixels.to(self.patch_embed.weight)))
        coordinates = torch.cat([ij.repeat(frames, 1) for frames, _, _, ij in patches])
        table_dtype = torch.float32 if self.rotary_fp32 else x.dtype
        positions = tuple(table.to(table_dtype) for table in _vision_rotary(coordinates, self.head_dim, self.theta))
        for layer in self.layers:
            x = layer(x, grids, positions)
        return x


class _MediaProjector(nn.Module):
    def __init__(self, config, vision, text_width):
        super().__init__()
        hidden = config.get("projector_hidden_size", 4096)
        bias = config.get("projector_bias", True)
        self.layer_norm = nn.LayerNorm(vision.width, eps=config.get("projector_layer_norm_eps", 1e-6))
        self.linear_1 = nn.Linear(vision.width * vision.merge**2, hidden, bias=bias)
        self.linear_2 = nn.Linear(hidden, text_width, bias=bias)
        self.activation = ACT2FN[config.get("projector_hidden_act", "gelu")]

    def forward(self, patches):
        merged = self.layer_norm(patches).reshape(-1, self.linear_1.in_features)
        return self.linear_2(self.activation(self.linear_1(merged)))


class StandaloneLfm3Vl(_ImageTokenDecoder):
    text_decoder_class = StandaloneLfm3
    vision_rotary_fp32 = False
    vision_options = frozenset({"image_grid_thw", "pixel_values_videos", "video_grid_thw"})

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.image_token_id = config.get("image_token_id", 125030)
        self.video_token_id = config.get("video_token_id", 125029)
        self.tied_weights = config.get("tie_word_embeddings", True)
        text = dict(config["text_config"])
        if text.get("model_type", "lfm3") != "lfm3" or self.image_token_id == self.video_token_id:
            raise ValueError("LFM3-VL requires LFM3 text and distinct image and video token IDs")
        text.update(model_type="lfm3", tie_word_embeddings=self.tied_weights,
                    quantization_config=config.get("quantization_config"))
        self.model = nn.Module()
        self.model.vision_tower = _VisionTower(config["vision_config"], rotary_fp32=self.vision_rotary_fp32)
        self.model.multi_modal_projector = _MediaProjector(config, self.model.vision_tower, text["hidden_size"])
        self._attach_decoder(text, self.text_decoder_class)

    def media_embeddings(
        self, input_ids, pixel_values, *, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None,
    ):
        media = ((self.image_token_id, pixel_values, image_grid_thw),
                 (self.video_token_id, pixel_values_videos, video_grid_thw))
        if any((pixels is None) != (grid is None) for _, pixels, grid in media):
            raise ValueError("Supply patch values and the corresponding grid together")
        if all(pixels is None for _, pixels, _ in media):
            return None
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        embeds = self.get_input_embeddings()(input_ids)
        for token, pixels, grid in media:
            if pixels is not None:
                features = self.model.multi_modal_projector(self.model.vision_tower(pixels, grid))
                embeds = self.merge_features(embeds, input_ids == token, features)
        return embeds

    @staticmethod
    def normalize_checkpoint_index(index):
        index = StandaloneLfm3.normalize_checkpoint_index(_normalize_image_checkpoint_index(index))

        def rename(name):
            if name.startswith("model.vision_tower."):
                for checkpoint, runtime in _VISION_ALIASES:
                    name = name.replace(checkpoint, runtime)
            return name

        return rename_checkpoint_keys(index, rename, "LFM3-VL")
