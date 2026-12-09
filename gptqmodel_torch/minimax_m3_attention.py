# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3 block selection and sparse grouped-query attention."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention import split_heads
from .compressed_cache import update_dense_compressed_states
from .decoder_variants import _PartialRotaryAttention
from .llama import _AppendCache, packed_linear
from .nn import apply_rotary_prefix
from .qwen_delta import OffsetRMSNorm


_SPARSE_TILE_BYTES = 8 * 1024**2


class MiniMaxM3Cache(_AppendCache):
    def __init__(self, windows):
        super().__init__(windows)
        self.index_keys = {}

    def update_compressed_states(self, states, layer_idx, counts, query_length):
        history = update_dense_compressed_states(self.index_keys.get(layer_idx), states, counts, query_length, 1)
        self.index_keys[layer_idx] = history
        return history


class _MiniMaxM3Attention(_PartialRotaryAttention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        eps = config["rms_norm_eps"]
        self.per_head_qk_norm = True
        self.q_norm = OffsetRMSNorm(head_dim, eps)
        self.k_norm = OffsetRMSNorm(head_dim, eps)


class _Indexer(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        self.heads = config["index_n_heads"]
        self.index_dim = config["index_head_dim"]
        width = config["hidden_size"]
        self.q_proj = packed_linear(config, width, self.heads * self.index_dim, group, False)
        self.k_proj = packed_linear(config, width, self.index_dim, group, False)
        self.q_norm = OffsetRMSNorm(self.index_dim, config["rms_norm_eps"])
        self.k_norm = OffsetRMSNorm(self.index_dim, config["rms_norm_eps"])

    def forward(self, hidden, rotations):
        projected = self.q_proj(hidden).unflatten(-1, (self.heads, self.index_dim))
        queries = self.q_norm(projected).transpose(1, 2)
        keys = self.k_norm(self.k_proj(hidden)).unsqueeze(1)
        return apply_rotary_prefix(queries, *rotations), apply_rotary_prefix(keys, *rotations).squeeze(1)


def _select_blocks(queries, keys, allowed, positions, block_size, topk, local):
    with torch.autocast(queries.device.type, enabled=False):
        scores = queries.float() @ keys.transpose(-1, -2)
    scores.masked_fill_(~allowed, -torch.inf)
    blocks = F.pad(scores, (0, (-keys.size(-2)) % block_size), value=-torch.inf).unflatten(-1, (-1, block_size))
    best = blocks.amax(-1)
    past = positions[:, None, :, None] // block_size - torch.arange(best.size(-1), device=keys.device)
    best.masked_fill_((past >= 0) & (past < local) & best.isfinite(), torch.inf)
    selected = best.argsort(dim=-1, descending=True, stable=True)[..., :topk]
    return selected


class MiniMaxM3IndexedAttention(_MiniMaxM3Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.indexer = _Indexer(config, group)
        self.block_size = config["index_block_size"]
        self.topk = config["index_topk_blocks"]
        self.local = config["index_local_blocks"]

    def forward(self, x, rotations, mask, cache, *, cache_slot=None):
        q, k, v = (split_heads(projection, self.head_dim) for projection in self.project_qkv(x))
        q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = self.position_and_cache(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), rotations, cache, cache_slot=cache_slot,
        )
        index_q, index_k = self.indexer(x, rotations)
        length, total = x.size(1), k.size(2)
        offsets = torch.arange(total, device=x.device)
        starts = offsets.new_full((x.size(0), 1), total - length)
        if getattr(cache, "is_paged_dispatch_cache", False):
            starts = offsets.new_tensor([request.position for request in cache.requests])[:, None]
        positions = starts + offsets[:length]
        if cache is not None:
            counts = (starts + torch.arange(length - total, length + 1, device=x.device)).clamp_min(0)
            index_k = cache.update_compressed_states(index_k, self.index, counts, length)
        output = self._indexed_attention(q, k, v, index_q, index_k, offsets, positions, mask)
        return self.project_output(output.transpose(1, 2).reshape(*x.shape[:2], -1))

    def _indexed_attention(self, q, k, v, index_q, index_k, offsets, positions, mask):
        batch, heads, length, width = q.shape
        groups, keys = k.shape[1:3]
        if mask is not None and mask.ndim == 4 and mask.size(1) not in (1, groups):
            raise ValueError("MiniMax M3 indexed masks must broadcast to the index head groups")
        max_keys = min(keys + (-keys) % self.block_size, self.topk * self.block_size)
        per_query = max(keys * 4, max_keys * width * k.element_size() * 2) * batch * groups
        tile_size = max(1, _SPARSE_TILE_BYTES // per_query)
        q = q.unflatten(1, (groups, heads // groups)).transpose(2, 3)
        index_k = index_k[:, None].float()
        rows = torch.arange(batch, device=q.device)[:, None, None, None]
        groups_idx = torch.arange(groups, device=q.device)[None, :, None, None]
        block_offsets = torch.arange(self.block_size, device=q.device)
        chunks = []
        for lo in range(0, length, tile_size):
            hi = min(length, lo + tile_size)
            allowed = (offsets <= positions[:, lo:hi, None])[:, None]
            extra = mask[..., lo:hi, :] if mask is not None and mask.size(-2) > 1 else mask
            if extra is not None:
                if extra.dtype == torch.bool:
                    allowed = allowed & extra
                else:
                    allowed = allowed & (extra > torch.finfo(extra.dtype).min)
            selected = _select_blocks(
                index_q[..., lo:hi, :], index_k, allowed, positions[:, lo:hi], self.block_size, self.topk, self.local,
            )
            selected = (selected[..., None] * self.block_size + block_offsets).flatten(-2)
            indices = selected.clamp_max(keys - 1)
            live = allowed.expand(batch, groups, hi - lo, keys).gather(-1, indices) & (selected < keys)
            if extra is not None and extra.dtype != torch.bool:
                gathered = extra.expand(batch, groups, hi - lo, keys).gather(-1, indices)
                live = gathered.masked_fill(~live, -torch.inf).to(q.dtype)
            queries = q[:, :, lo:hi].reshape(-1, heads // groups, 1, width)
            selected_keys = indices.size(-1)
            attn = F.scaled_dot_product_attention(
                queries,
                k[rows, groups_idx, indices].reshape(-1, 1, selected_keys, width),
                v[rows, groups_idx, indices].reshape(-1, 1, selected_keys, width),
                attn_mask=live.reshape(-1, 1, 1, selected_keys),
            )
            chunks.append(attn.reshape(batch, groups, hi - lo, heads // groups, width))
        return torch.cat(chunks, dim=2).transpose(2, 3).reshape(batch, heads, length, width)
