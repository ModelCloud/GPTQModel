# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fused-QKV SigLIP patch encoder shared by DeepSeek-VL2 and MiniCPM-V."""

import torch
from torch import nn
from torch.nn import functional as F

from .llava import _VisionAttention, _VisionLayer, _VisionMLP


class _TileAttention(_VisionAttention):
    output_projection_name = "proj"

    def __init__(self, config):
        super().__init__(config, fused_qkv=True)


class _TileBlock(_VisionLayer):
    attention_class = _TileAttention


class FusedPatchEncoder(nn.Module):
    def __init__(self, config, *, resize_positions=False, hidden_act="gelu_pytorch_tanh"):
        super().__init__()
        width, patch = config["width"], config["patch_size"]
        self.image_size = config["image_size"]
        self.resize_positions = resize_positions
        self.patch_side = self.image_size // patch
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, width, patch, stride=patch)
        self.pos_embed = nn.Parameter(torch.empty(1, self.patch_side**2, width))
        block = {
            "hidden_size": width, "attention_heads": config["heads"],
            "intermediate_size": int(width * config["mlp_ratio"]),
            "layer_norm_eps": 1e-6, "hidden_act": hidden_act,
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
        grid = conv(pixels.to(conv.weight))
        position = self.pos_embed
        size = grid.shape[-2:]
        if self.resize_positions and size != (self.patch_side, self.patch_side):
            table = position.unflatten(1, (self.patch_side, self.patch_side)).movedim(-1, 1)
            resized = F.interpolate(table.float(), size=size, mode="bicubic", align_corners=False, antialias=True)
            position = resized.flatten(2).transpose(1, 2).to(position.dtype)
        return self.norm(self.blocks(grid.flatten(2).transpose(1, 2) + position))


_BLOCK_OWNERS = {"attn": "self_attn", "norm1": "input_layernorm", "norm2": "post_attention_layernorm"}
_CHECKPOINT_OWNERS = {value: key for key, value in _BLOCK_OWNERS.items()}


def tile_checkpoint_name(name, prefix, *, export=False):
    """Translate one fused vision block between timm and package owners."""
    if not name.startswith(prefix):
        return name
    parts = name[len(prefix):].split(".", 2)
    if len(parts) != 3 or not parts[0].isdecimal():
        return name
    index, owner, rest = parts
    names = _CHECKPOINT_OWNERS if export else _BLOCK_OWNERS
    if export and rest.startswith("fused_qkv"):
        rest = "qkv" + rest[len("fused_qkv"):]
    return f"{prefix}{index}.{names.get(owner, owner)}.{rest}"
