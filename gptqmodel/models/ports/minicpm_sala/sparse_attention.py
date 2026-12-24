# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pure-PyTorch InfLLM-v2 block selection and sparse grouped-query attention."""

from __future__ import annotations

import torch
from torch.nn import functional as F


_SCORE_BUDGET = 8_000_000
_MAX_QUERY_CHUNK = 1024


def _compressed_keys(keys: torch.Tensor, kernel_size: int, stride: int) -> torch.Tensor:
    """Mean-pool overlapping key chunks.

    ``keys`` is ``[kv_heads, length, head_dim]``. The result is
    ``[kv_heads, chunks, head_dim]`` with chunks at starts ``0, stride, ...``
    whose full ``kernel_size`` window fits inside ``length``.
    """

    if keys.size(1) < kernel_size:
        return keys.new_empty((keys.size(0), 0, keys.size(2)))
    return keys.unfold(1, kernel_size, stride).mean(dim=-1)


def _allowed_chunk_counts(
    query_positions: torch.Tensor,
    kernel_size: int,
    stride: int,
    chunks: int,
) -> torch.Tensor:
    """Count compressed chunks whose complete window ends at or before a query."""

    counts = torch.where(
        query_positions + 1 >= kernel_size,
        (query_positions + 1 - kernel_size) // stride + 1,
        torch.zeros_like(query_positions),
    )
    return counts.clamp(0, chunks)


def _stage1_probabilities(
    query: torch.Tensor,
    k1: torch.Tensor,
    k2: torch.Tensor,
    query_positions: torch.Tensor,
    kernel_size: int,
    stride: int,
    scale: float,
) -> torch.Tensor:
    """Return per-KV-head fine scores normalized by the coarse K2 LSE.

    ``query`` is ``[q_heads, q_len, head_dim]``; ``k1`` and ``k2`` are
    ``[kv_heads, chunks, head_dim]``.  The K2 windows (four times the K1
    window and stride) provide the coarse max/sum normalization.  The K1
    scores are normalized by that coarse LSE, summed over the query-head
    group, and rounded to BF16 before block pooling, matching the released
    kernel boundary.
    """

    kv_heads = k1.size(0)
    q_heads = query.size(0)
    if k1.size(1) == 0:
        return torch.zeros(
            (kv_heads, query.size(1), 0),
            dtype=torch.float32,
            device=query.device,
        )
    if k2.size(1) == 0:
        return torch.zeros(
            (kv_heads, query.size(1), k1.size(1)),
            dtype=torch.float32,
            device=query.device,
        )
    groups = q_heads // kv_heads
    grouped = query.reshape(kv_heads, groups, query.size(1), query.size(-1)).float()

    coarse_kernel = kernel_size * 4
    coarse_stride = stride * 4
    coarse_scores = torch.einsum("kgqd,kcd->kgqc", grouped, k2.float()) * scale
    coarse_counts = _allowed_chunk_counts(
        query_positions, coarse_kernel, coarse_stride, k2.size(1)
    )
    coarse_ids = torch.arange(k2.size(1), device=query.device)
    coarse_allowed = (
        coarse_ids[None, None, None, :] < coarse_counts[None, None, :, None]
    )
    coarse_scores = coarse_scores.masked_fill(~coarse_allowed, float("-inf"))
    coarse_max = coarse_scores.max(dim=-1, keepdim=True).values
    coarse_finite = torch.isfinite(coarse_max)
    shifted_coarse = coarse_scores - torch.where(
        coarse_finite, coarse_max, torch.zeros_like(coarse_max)
    )
    coarse_exp = torch.where(
        coarse_allowed & coarse_finite,
        shifted_coarse.exp(),
        torch.zeros_like(shifted_coarse),
    )
    coarse_sum = coarse_exp.sum(dim=-1, keepdim=True)

    fine_scores = torch.einsum("kgqd,kcd->kgqc", grouped, k1.float()) * scale
    fine_counts = _allowed_chunk_counts(
        query_positions, kernel_size, stride, k1.size(1)
    )
    fine_ids = torch.arange(k1.size(1), device=query.device)
    fine_allowed = (
        fine_ids[None, None, None, :] < fine_counts[None, None, :, None]
    )
    valid = fine_allowed & coarse_finite & (coarse_sum > 0)
    shifted_fine = fine_scores - torch.where(
        coarse_finite, coarse_max, torch.zeros_like(coarse_max)
    )
    numerators = torch.where(
        valid, shifted_fine.exp(), torch.zeros_like(shifted_fine)
    )
    probabilities = numerators / coarse_sum.clamp_min(
        torch.finfo(numerators.dtype).tiny
    )
    summed = probabilities.sum(dim=1)
    return summed.to(torch.bfloat16).to(torch.float32)


def _pool_block_scores(
    probabilities: torch.Tensor,
    query_positions: torch.Tensor,
    key_length: int,
    sparse_config,
) -> torch.Tensor:
    """Max-pool chunk probabilities into token blocks and force local blocks."""

    block_size = sparse_config.block_size
    pool_stride = block_size // sparse_config.kernel_stride
    pool_kernel = pool_stride + 1
    block_count = (key_length + block_size - 1) // block_size
    chunk_count = probabilities.size(-1)
    padded_length = chunk_count + 1
    required_length = (block_count - 1) * pool_stride + pool_kernel
    right_padding = max(0, required_length - padded_length)
    pooled_input = F.pad(
        probabilities,
        (1, right_padding),
        value=float("-inf"),
    )
    windows = pooled_input.unfold(-1, pool_kernel, pool_stride)
    block_scores = windows.max(dim=-1).values[..., :block_count]
    query_blocks = query_positions // block_size
    blocks = torch.arange(block_count, device=probabilities.device)
    forced = (blocks[None, :] < sparse_config.init_blocks) | (
        (query_blocks[:, None] >= blocks[None, :])
        & (query_blocks[:, None] <= blocks[None, :] + sparse_config.window_size // block_size)
    )
    return torch.where(forced[None, :, :], float("inf"), block_scores)


def _select_blocks(
    probabilities: torch.Tensor,
    query_positions: torch.Tensor,
    key_length: int,
    sparse_config,
) -> torch.Tensor:
    """Select ascending block indices, masking future blocks with ``-1``."""

    block_scores = _pool_block_scores(probabilities, query_positions, key_length, sparse_config)
    block_count = block_scores.size(-1)
    local_blocks = sparse_config.window_size // sparse_config.block_size
    selected_count = min(sparse_config.topk + local_blocks, block_count)
    query_blocks = query_positions // sparse_config.block_size
    # The released kernel selects from the full block-score vector and then
    # replaces selected future blocks with ``-1``.  Stable descending argsort
    # gives a deterministic ascending block-index tie break.
    order = block_scores.argsort(dim=-1, descending=True, stable=True)
    selected = order[..., :selected_count].sort(dim=-1).values
    return selected.masked_fill(selected > query_blocks[None, :, None], -1)


def _attend_selected_blocks(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    selected: torch.Tensor,
    query_positions: torch.Tensor,
    sparse_config,
    scale: float,
) -> torch.Tensor:
    """Attend to selected 64-token blocks with online softmax per query chunk."""

    q_heads, query_length, head_dim = query.shape
    kv_heads = key.size(0)
    groups = q_heads // kv_heads
    key_length = key.size(1)
    block_size = sparse_config.block_size
    padded_key_length = (key_length + block_size - 1) // block_size * block_size
    block_count = padded_key_length // block_size
    block_offsets = torch.arange(block_size, device=query.device)
    key_float = key.float()
    value_float = value.float()
    output = query.new_zeros((q_heads, query_length, head_dim), dtype=torch.float32)

    for group in range(kv_heads):
        group_query = query[group * groups : (group + 1) * groups].float()
        group_key = F.pad(key_float[group], (0, 0, 0, padded_key_length - key_length))
        group_value = F.pad(value_float[group], (0, 0, 0, padded_key_length - key_length))
        key_blocks = group_key.view(block_count, block_size, head_dim)
        value_blocks = group_value.view(block_count, block_size, head_dim)
        selected_group = selected[group]

        running_max = torch.full(
            (groups, query_length),
            float("-inf"),
            dtype=torch.float32,
            device=query.device,
        )
        running_sum = torch.zeros(
            (groups, query_length),
            dtype=torch.float32,
            device=query.device,
        )
        accumulator = torch.zeros(
            (groups, query_length, head_dim),
            dtype=torch.float32,
            device=query.device,
        )

        for slot in range(selected_group.size(-1)):
            block_indices = selected_group[:, slot]
            valid_block = block_indices >= 0
            safe_block = block_indices.clamp(0, block_count - 1)
            slot_keys = key_blocks[safe_block]
            slot_values = value_blocks[safe_block]
            token_positions = safe_block[:, None] * block_size + block_offsets[None, :]
            token_valid = (
                valid_block[:, None]
                & (token_positions < key_length)
                & (token_positions <= query_positions[:, None])
            )
            logits = torch.einsum("gqd,qkd->gqk", group_query, slot_keys) * scale
            logits = logits.masked_fill(~token_valid[None, :, :], float("-inf"))
            slot_max = logits.max(dim=-1).values
            new_max = torch.maximum(running_max, slot_max)
            finite_max = torch.isfinite(new_max)
            previous_finite = torch.isfinite(running_max)
            alpha = torch.where(
                finite_max & previous_finite,
                torch.exp(running_max - new_max),
                torch.zeros_like(running_max),
            )
            beta = torch.where(
                finite_max[:, :, None] & token_valid[None, :, :],
                torch.exp(logits - new_max[:, :, None]),
                torch.zeros_like(logits),
            )
            running_sum = running_sum * alpha + beta.sum(dim=-1)
            accumulator = accumulator * alpha[:, :, None] + torch.einsum(
                "gqk,qkd->gqd", beta, slot_values
            )
            running_max = new_max

        normalized = torch.where(
            running_sum[:, :, None] > 0,
            accumulator / running_sum[:, :, None].clamp_min(
                torch.finfo(accumulator.dtype).tiny
            ),
            torch.zeros_like(accumulator),
        )
        output[group * groups : (group + 1) * groups] = normalized

    return output.to(query.dtype)


def sparse_gqa_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_positions: torch.Tensor,
    sparse_config,
    scale: float,
    compressed: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor | None:
    """Run InfLLM-v2 selection and sparse attention for one unpadded sequence.

    Returns ``None`` when the sequence is shorter than the compression kernel,
    in which case the caller should use dense causal attention.
    """

    if key.size(1) < sparse_config.kernel_size:
        return None
    if compressed is None:
        k1 = _compressed_keys(key, sparse_config.kernel_size, sparse_config.kernel_stride)
        k2 = _compressed_keys(
            key, sparse_config.kernel_size * 4, sparse_config.kernel_stride * 4
        )
    else:
        k1, k2 = compressed
    if k1.size(1) == 0:
        return None

    kv_heads = key.size(0)
    q_heads = query.size(0)
    groups = q_heads // kv_heads
    per_query = max(1, kv_heads * groups * k1.size(1))
    query_chunk = max(1, min(_MAX_QUERY_CHUNK, _SCORE_BUDGET // per_query))
    query_chunk = min(query_chunk, query.size(1))
    output = torch.zeros(
        (q_heads, query.size(1), query.size(-1)),
        dtype=query.dtype,
        device=query.device,
    )
    for start in range(0, query.size(1), query_chunk):
        stop = min(query.size(1), start + query_chunk)
        query_chunk_tensor = query[:, start:stop]
        positions = query_positions[start:stop]
        probabilities = _stage1_probabilities(
            query_chunk_tensor,
            k1,
            k2,
            positions,
            sparse_config.kernel_size,
            sparse_config.kernel_stride,
            scale,
        )
        selected = _select_blocks(
            probabilities,
            positions,
            key.size(1),
            sparse_config,
        )
        chunk_output = _attend_selected_blocks(
            query_chunk_tensor,
            key,
            value,
            selected,
            positions,
            sparse_config,
            scale,
        )
        output[:, start:stop] = chunk_output
    return output
