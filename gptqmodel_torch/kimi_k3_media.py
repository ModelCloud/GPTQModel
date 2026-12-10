# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MoonViT-V2 and variable-length prepared-media prefill for Kimi K3."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .llava import _ExpandedPromptPrefill
from .model_config import _positive_float, _positive_int
from .moonvit import moonvit_grids, moonvit_merge, moonvit_position_tables
from .nn import rotate_pairs
from .qwen2_vl import _segmented_vision_attention


class _MoonV2Block(nn.Module):
    def __init__(self, width, heads, query_width, inner):
        super().__init__()
        self.heads = heads
        self.head_dim = query_width // heads
        self.norm0 = nn.RMSNorm(width)
        self.input_layernorm = nn.RMSNorm(width)
        self.wqkv = nn.Linear(width, 3 * query_width, bias=False)
        self.wo = nn.Linear(query_width, width, bias=False)
        self.mlp = nn.Module()
        self.mlp.fc0 = nn.Linear(width, inner, bias=False)
        self.mlp.fc1 = nn.Linear(inner, width, bias=False)

    def forward(self, tokens, cos, sin, lengths):
        shape = (tokens.size(0), 3, self.heads, self.head_dim)
        q, k, v = self.wqkv(self.norm0(tokens)).reshape(shape).unbind(1)
        q, k = (rotate_pairs(value.float(), sin, cos).to(v.dtype) for value in (q, k))
        features = _segmented_vision_attention(q, k, v, lengths)
        tokens = tokens + self.wo(features.flatten(1))
        return tokens + self.mlp.fc1(F.gelu(self.mlp.fc0(self.input_layernorm(tokens)), approximate="tanh"))


class MoonViTV2(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = _positive_int(config["vt_hidden_size"], "vt_hidden_size")
        depth = _positive_int(config["layers_hidden"], "vision_config.layers_hidden")
        heads = _positive_int(config["attention_heads"], "vt_num_attention_heads")
        query_width = _positive_int(config["qkv_hidden_size"], "qkv_hidden_size")
        if query_width % (4 * heads) or width % 2:
            raise ValueError("Invalid MoonViT-V2 rotary or temporal embedding width")
        self.kernel = tuple(config.get("merge_kernel_size", (2, 2)))
        if len(self.kernel) != 2 or any(type(size) is not int or size < 1 for size in self.kernel):
            raise ValueError("MoonViT-V2 merge_kernel_size must contain two positive integers")
        self.head_dim = query_width // heads
        self.max_frames = _positive_int(config["init_pos_emb_time"], "init_pos_emb_time")
        self.patch_embed = nn.Module()
        patch = _positive_int(config["patch_size"], "patch_size")
        self.patch_embed.proj = nn.Conv2d(3, width, patch, stride=patch, bias=False)
        self.patch_embed.pos_emb = nn.Module()
        height = _positive_int(config["init_pos_emb_height"], "init_pos_emb_height")
        image_width = _positive_int(config["init_pos_emb_width"], "init_pos_emb_width")
        self.patch_embed.pos_emb.weight = nn.Parameter(torch.empty(height, image_width, width))
        inner = _positive_int(config["vt_intermediate_size"], "vt_intermediate_size")
        self.encoder = nn.Module()
        self.encoder.blocks = nn.ModuleList(_MoonV2Block(width, heads, query_width, inner) for _ in range(depth))
        self.encoder.final_layernorm = nn.RMSNorm(width)

    def forward(self, pixels, grid):
        patch = self.patch_embed.proj
        grids = moonvit_grids(pixels, grid, patch, self.kernel, self.max_frames, "MoonViT-V2")
        if any(max(h, w) > 512 for _, h, w, _ in grids):
            raise ValueError("MoonViT-V2 grid exceeds its rotary position extent")
        lengths = [t * h * w for t, h, w, _ in grids]
        positions, phase = moonvit_position_tables(
            self.patch_embed.pos_emb.weight, grids, self.head_dim, 10000., self.max_frames, "bilinear",
        )
        cos, sin = phase[:, None].cos(), phase[:, None].sin()
        tokens = patch(pixels.to(patch.weight)).flatten(1) + positions
        for layer in self.encoder.blocks:
            tokens = layer(tokens, cos, sin, lengths)
        return moonvit_merge(self.encoder.final_layernorm(tokens), grids, lengths, self.kernel)


class K3Projector(nn.Module):
    def __init__(self, config, width):
        super().__init__()
        merged = config["mm_hidden_size"] * math.prod(config.get("merge_kernel_size", (2, 2)))
        self.proj = nn.Sequential(nn.Linear(merged, merged, bias=False), nn.GELU(), nn.Linear(merged, width, bias=False))
        self.post_norm = nn.RMSNorm(width, eps=_positive_float(config["projector_ln_eps"], "projector_ln_eps"))

    def forward(self, tokens):
        return self.post_norm(self.proj(tokens.flatten(1)))


def validate_moonvit_v2(config, text_width):
    if (
        config.get("norm_type") != "rmsnorm" or config.get("mm_projector_type") != "patchmergerv2"
        or config.get("pos_emb_type") != "divided_fixed" or config.get("pos_emb_interpolation_mode") != "bilinear"
        or config.get("merge_type") != "sd2_tpool" or config.get("mlp_type") != "mlp2"
        or config.get("activation_func", "gelu_pytorch_tanh") != "gelu_pytorch_tanh"
        or config.get("projector_hidden_act", "gelu") != "gelu"
        or any(config.get(flag) for flag in ("attn_bias", "linear_bias", "patch_embed_proj_bias"))
        or config["mm_hidden_size"] != config["vt_hidden_size"] or config["text_hidden_size"] != text_width
    ):
        raise ValueError("Kimi K3 prepared media requires the released MoonViT-V2 and post-normalized projector")


def expand_k3_media(ids, embeds, mask, features, sizes, image_id, pad_id):
    if mask is None:
        mask = torch.ones_like(ids)
    if mask.shape != ids.shape or not ((mask == 0) | (mask == 1)).all():
        raise ValueError("Kimi K3 requires a binary prompt attention mask matching input_ids")
    positions = [(row == image_id).nonzero().flatten().tolist() for row in ids]
    if sum(map(len, positions)) != len(sizes):
        raise ValueError("Kimi K3 media geometry must match the number of prompt placeholders")
    pad_left = ids[:, -1].ne(pad_id).all().item()
    features = iter(features.split(sizes))
    embeds = embeds.masked_fill(ids.eq(pad_id).unsqueeze(-1), 0)
    expanded, masks = [], []
    for embeddings, visible, markers in zip(embeds, mask, positions, strict=True):
        pieces, mask_pieces = [], []
        start = 0
        for position in markers:
            patch = next(features)
            pieces.extend((embeddings[start:position], patch))
            mask_pieces.extend((visible[start:position], visible.new_ones(patch.size(0))))
            start = position + 1
        expanded.append(torch.cat((*pieces, embeddings[start:])))
        masks.append(torch.cat((*mask_pieces, visible[start:])))
    length = max(row.size(0) for row in expanded)
    offsets = [length - row.size(0) for row in expanded]
    padding = [(offset, 0) if pad_left else (0, offset) for offset in offsets]
    embeddings = torch.stack([F.pad(row, (0, 0, *pad)) for row, pad in zip(expanded, padding, strict=True)])
    attention_mask = torch.stack([F.pad(row, pad) for row, pad in zip(masks, padding, strict=True)])
    return embeddings, attention_mask


def continue_k3_media_mask(cache, mask, length):
    expanded, prompt = cache.media_attention_mask, cache.media_prompt_mask
    if expanded.size(-1) != cache.get_seq_length():
        raise ValueError("Kimi K3 expanded attention mask does not match the cache length")
    if mask is None:
        suffix = expanded.new_ones(expanded.size(0), length)
    else:
        if mask.ndim != 2 or mask.size(0) != expanded.size(0) or mask.size(-1) < length:
            raise ValueError("Kimi K3 continuation mask must include the cached prompt")
        prefix, suffix = mask[:, :-length], mask[:, -length:]
        if not (torch.equal(prefix, prompt) or torch.equal(prefix, expanded)) or not ((suffix == 0) | (suffix == 1)).all():
            raise ValueError("Kimi K3 continuation mask must preserve the cached prompt and use a binary suffix")
    return torch.cat((expanded, suffix.to(expanded)), dim=-1), torch.cat((prompt, suffix.to(prompt)), dim=-1)


class K3MediaPrefill(_ExpandedPromptPrefill):
    def expand_inputs(self, input_ids, attention_mask, values):
        return self.model.prepare_media_inputs(input_ids, attention_mask, **values)
