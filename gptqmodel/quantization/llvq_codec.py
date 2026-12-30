# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel LLVQ shape-gain format. See docs/llvq.md for index ordering."""

from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch

from ..utils.deterministic_order import deterministic_topk
from ..utils.torch import dynamo_is_compiling
from .tetra_codec import _golay_words


MAX_COLUMN_SCALE = 32
RADIUS_SQUARED = 192
SHAPE_COUNT = 111043117458001
GAIN_BIT = 1 << 47
COSET_BUCKET_SHIFT = 35
WEIGHTS = (0, 8, 12, 16, 24)
_COLUMN_SCALE_ROW_CHUNK = 1024
_COLUMN_SCALE_COL_CHUNK = 512
LLVQ_SEARCH = {
    "fast": {"shells": (12, 6), "candidates": 1},
    "balanced": {"shells": (12, 11, 9, 6), "candidates": 4},
    "all_shells": {"shells": tuple(range(12, 1, -1)), "candidates": 8},
}


def llvq_column_scales(weight: torch.Tensor) -> torch.Tensor:
    """Equalize unusually quiet input columns before mixing them in the rotation.

    Use the typical magnitude across output rows: a few large entries can
    hide an otherwise near-zero column from an RMS statistic. Normalize each
    row first so high-gain output rows do not determine the input scales.
    """
    rows, cols = weight.shape
    tiny = torch.finfo(weight.dtype).tiny
    row_peak = torch.empty(rows, dtype=weight.dtype, device=weight.device)
    row_rms = torch.empty(rows, dtype=weight.dtype, device=weight.device)
    column_peak = torch.zeros(cols, dtype=weight.dtype, device=weight.device)
    row_chunk = max(1, _COLUMN_SCALE_ROW_CHUNK)
    for start in range(0, rows, row_chunk):
        stop = min(start + row_chunk, rows)
        block = weight[start:stop].abs()
        peak = block.amax(dim=1)
        row_peak[start:stop] = peak
        column_peak = torch.maximum(column_peak, block.amax(dim=0))
        normalized = block.div_(peak.clamp_min(tiny).unsqueeze(1))
        row_rms[start:stop] = (
            normalized.square().mean(dim=1).sqrt().clamp_min(tiny)
        )
        del block, normalized
    live_rows = row_peak != 0
    live_count = int(live_rows.sum().item())
    if live_count == 0:
        return weight.new_ones((cols,))
    col_chunk = max(1, _COLUMN_SCALE_COL_CHUNK)
    typical = torch.empty(cols, dtype=weight.dtype, device=weight.device)
    for start in range(0, cols, col_chunk):
        stop = min(start + col_chunk, cols)
        block = weight[:, start:stop].abs()
        block.div_(row_peak.clamp_min(tiny).unsqueeze(1))
        block.div_(row_rms.unsqueeze(1))
        if live_count != rows:
            block = block[live_rows]
        typical[start:stop] = block.median(dim=0).values
        del block
    positive_typical = typical[typical > 0]
    if positive_typical.numel() == 0:
        return torch.ones_like(typical)
    reference = positive_typical.median()
    scale = (reference / typical.clamp_min(tiny)).clamp(1, MAX_COLUMN_SCALE)
    # Leave ordinary columns alone. Limit amplification to five binary orders
    # and keep finite source values representable in coding coordinates.
    safe = column_peak <= torch.finfo(weight.dtype).max / scale
    return torch.where((scale >= 2) & safe, scale, 1.0)


class Tables(NamedTuple):
    golay: torch.Tensor
    order: torch.Tensor
    group: torch.Tensor
    offsets: torch.Tensor
    values: torch.Tensor
    cumulative: torch.Tensor
    coset_buckets: torch.Tensor


@lru_cache(maxsize=1)
# Dynamo bypasses lru_cache and would trace the 4096-row NumPy table construction.
@torch.compiler.assume_constant_result
def _cpu_tables():
    # For a fixed coset and Golay weight, permuting the one positions
    # first makes suffix counts independent of the actual Golay codeword.
    golay = np.array([[(word >> i) & 1 for i in range(24)] for word in _golay_words()])
    weights = golay.sum(axis=1)
    groups = np.searchsorted(WEIGHTS, weights)
    order = np.argsort(-golay, axis=1, kind="stable")
    cumulative = np.zeros((10, 24, RADIUS_SQUARED + 1, 2, 7), dtype=np.int64)
    values = np.zeros((10, 24, 7), dtype=np.int64)
    sizes = []
    for group in range(10):
        parity, wi = divmod(group, 5)
        suffix = np.zeros((RADIUS_SQUARED + 1, 2), dtype=np.int64)
        suffix[:, 0] = 1
        for i in reversed(range(24)):
            residue = parity + 2 * (i < WEIGHTS[wi])
            symbols = [x for x in range(-13, 14) if (x - residue) % 4 == 0]
            counts = cumulative[group, i]
            for j, x in enumerate(symbols):
                values[group, i, j] = x
                parity_flip = ((x - residue) // 4) & 1
                energy = x * x
                legal = suffix[:RADIUS_SQUARED + 1 - energy]
                counts[energy:, :, j] = legal[:, ::-1] if parity_flip else legal
            np.cumsum(counts, axis=-1, out=counts)
            suffix = counts[:, :, -1]
        sizes.append(suffix[RADIUS_SQUARED, parity])
    groups = np.concatenate((groups, groups + 5))
    offsets = np.concatenate(([0], np.cumsum(np.asarray(sizes)[groups])))
    assert offsets[-1] == SHAPE_COUNT
    # A bucket crosses at most three coset boundaries. Cover all 47-bit
    # shapes so the decoder's bucket lookup always stays in bounds.
    bucket_size = 1 << COSET_BUCKET_SHIFT
    assert 3 * np.diff(offsets).min() >= bucket_size
    bucket_starts = np.arange(0, GAIN_BIT, bucket_size, dtype=np.int64)
    coset_buckets = np.searchsorted(offsets[1:-1], bucket_starts, side="right").astype(np.int32)
    arrays = (golay.astype(np.float32), order, groups, offsets, values, cumulative, coset_buckets)
    return Tables(*(torch.from_numpy(x) for x in arrays))


@lru_cache(maxsize=8)
def llvq_tables(device):
    return Tables(*(x.to(device) for x in _cpu_tables()))


@lru_cache(maxsize=1)
def _cuda_kernels():
    try:
        from . import llvq_cuda
    except ImportError:
        return None
    return llvq_cuda


def _kernels(tensor):
    # The driver launch consumes raw pointers. Keep fullgraph traces in Torch.
    if dynamo_is_compiling():
        return None
    if tensor.is_cuda and torch.version.cuda is not None and torch.version.hip is None:
        return _cuda_kernels()
    return None


def _walk(t, coset, *, points=None, rank=None):
    """Rank or unrank a coordinate sequence using exact integer suffix counts."""
    group = t.group[coset]
    parity = coset // 4096
    remaining = torch.full_like(group, RADIUS_SQUARED)
    order = t.order[coset % 4096]
    coordinates = []
    if points is not None:
        ordered = points.gather(1, order)
        rank = torch.zeros_like(group)
    for i in range(24):
        cumulative = t.cumulative[group, i, remaining, parity]
        values = t.values[group, i]
        if points is None:
            j = (rank[:, None] >= cumulative).sum(1, keepdim=True)
            x = values.gather(1, j).squeeze(1)
            coordinates.append(x)
        else:
            x = ordered[:, i]
            j = (values == x[:, None]).int().argmax(1, keepdim=True)
        offset = cumulative.gather(1, (j - 1).clamp_min(0)).squeeze(1) * (j.squeeze(1) > 0)
        rank = rank - offset if points is None else rank + offset
        residue = coset // 4096 + 2 * t.golay[coset % 4096, order[:, i]].long()
        parity = parity ^ (((x - residue) // 4) & 1)
        remaining = remaining - x.square()
    if points is not None:
        return rank + t.offsets[coset]
    ordered = torch.stack(coordinates, dim=1)
    return torch.empty_like(ordered).scatter_(1, order, ordered)


def _invalid_llvq_word_kind(words, gain_count):
    """Return the out-of-range field of packed words, or ``None`` when valid."""

    shape = words & (GAIN_BIT - 1)
    gain = words >> 47
    if not bool(((shape >= SHAPE_COUNT) | (gain < 0) | (gain >= gain_count)).any()):
        return None
    return "shell" if bool((shape >= SHAPE_COUNT).any()) else "gain"


def _validate_llvq_words(words, gain_count):
    if dynamo_is_compiling():
        shape = words & (GAIN_BIT - 1)
        gain = words >> 47
        valid = (shape < SHAPE_COUNT) & (gain >= 0) & (gain < gain_count)
        # Keep a tensor assertion in the graph so Dynamo preserves the message.
        # Check the reduced flag on the host before launching the decoder.
        torch._assert_async(
            valid.all().cpu(),
            "LLVQ decode received an invalid shell or gain index.",
        )
        return
    invalid = _invalid_llvq_word_kind(words, gain_count)
    if invalid is not None:
        raise ValueError(f"LLVQ decode received an invalid {invalid} index.")


def llvq_decode_words(words, scales, gains, tables, *, dtype=torch.float32):
    # Keep the 24-coordinate permutations and suffix-count scratch bounded
    # on full-width layers, including the Hessian replay path.
    gain = words >> 47
    gain_count = gains.numel()
    kernels = _kernels(words)
    batch = 262144 if kernels is not None else 8192
    if dtype != torch.float32:
        scales = scales.to(dtype)
        gains = gains.to(dtype)
    decoded = scales.new_empty((words.numel(), 24), dtype=dtype)
    for start in range(0, words.numel(), batch):
        stop = start + batch
        _validate_llvq_words(words[start:stop], gain_count)
        if kernels is not None:
            points = kernels.walk(words[start:stop], None, tables)
        else:
            shape = words[start:stop] & (GAIN_BIT - 1)
            coset = torch.searchsorted(tables.offsets[1:], shape, right=True)
            points = _walk(tables, coset, rank=shape - tables.offsets[coset])
        if points.dtype != dtype:
            points = points.to(dtype)
        # The normalized direction is scratch for this chunk only.  Divide in
        # place and fold the block scale before the copy so no second full
        # chunk-sized float plane is allocated.
        norm = points.norm(2, dim=1, keepdim=True).clamp_min(1e-12)
        points.div_(norm)
        points.mul_((scales[start:stop] * gains[gain[start:stop]]).unsqueeze(1))
        decoded[start:stop] = points
    return decoded, gain


def _candidates(target, parity, t, count):
    # Compare the separable distance costs of all 4096 Golay residues.
    # Repair the sum constraint at the cheapest coordinate of each shortlisted residue.
    a = ((target - parity) / 4).round() * 4 + parity
    b = ((target - parity - 2) / 4).round() * 4 + parity + 2
    difference = (target - b).square() - (target - a).square()
    costs = difference @ t.golay.T
    kernels = _kernels(costs)
    if kernels is not None and count > 1:
        code = kernels.shortlist(costs, count)
    elif count == 1:
        code = costs.argmin(1, keepdim=True)
    else:
        _, code = deterministic_topk(costs, count, largest=False)
    mask = t.golay[code].bool()
    point = torch.where(mask, b[:, None], a[:, None])
    flips = (((point.long() - parity - 2 * mask.long()) // 4).sum(-1) - parity) & 1
    residual = target[:, None] - point
    pos = residual.abs().argmax(-1, keepdim=True)
    step = torch.where(residual.gather(-1, pos) >= 0, 4., -4.)
    point.scatter_add_(-1, pos, step * flips[..., None])
    return point, code + 4096 * parity


def llvq_encode_blocks(blocks, scales, gains, tables, *, shells, candidates):
    words = []
    batch = 2048 if _kernels(blocks) is not None else 256
    for block, scale in zip(blocks.split(batch), scales.split(batch)):
        normalized = block / scale[:, None]
        direction = torch.nn.functional.normalize(normalized, dim=1)
        best = torch.zeros_like(block)
        coset = torch.zeros_like(scale, dtype=torch.long)
        score = torch.zeros_like(scale)
        rows = torch.arange(len(block), device=block.device)
        for shell in shells:
            # Eq. (1) has squared norm 2m; our integer coordinates are sqrt(8) larger.
            target = direction * (16 * shell) ** 0.5
            for parity in (0, 1):
                point, candidate = _candidates(target, parity, tables, candidates)
                energy = point.square().sum(-1)
                dots = (point * normalized[:, None]).sum(-1) / energy.clamp_min(1).sqrt()
                dots.masked_fill_(energy > RADIUS_SQUARED, -torch.inf)
                dot, winner = dots.max(1)
                take = dot > score
                best = torch.where(take[:, None], point[rows, winner], best)
                coset = torch.where(take, candidate[rows, winner], coset)
                score = torch.where(take, dot, score)
        gain = (score[:, None] - gains).abs().argmin(1)
        # The origin is a valid shell point and reconstructs zero at either gain.
        zero = 2 * score <= gains[gain]
        best = best.masked_fill(zero[:, None], 0)
        coset = coset.masked_fill(zero, 0)
        kernels = _kernels(best)
        rank = kernels.walk(best, coset, tables) if kernels is not None else _walk(tables, coset, points=best.long())
        words.append(rank | (gain << 47))
    return torch.cat(words), None, None
