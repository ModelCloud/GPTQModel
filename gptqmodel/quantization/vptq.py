# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
#
# VPTQ (Vector Post-Training Quantization) weight quantizer.
#
# Algorithm reference: https://github.com/microsoft/VPTQ (MIT licensed),
# "VPTQ: Extreme Low-bit Vector Post-Training Quantization for Large Language
# Models" (https://arxiv.org/abs/2409.17066). The implementation below is a
# Torch-only port of the reference quantization recipe:
#
#   1. collect the per-module Hessian H = E[x^T x] from calibration data
#   2. optionally re-order input channels by descending Hessian diagonal and
#      normalize per-channel ranges
#   3. split each weight column into sub-vectors along `out_features` and
#      learn a per-group codebook with weighted k-means
#   4. run a GPTQ-style sequential pass that compensates each column's vector
#      quantization error with the inverse Hessian
#   5. optionally learn a residual codebook over the remaining error and
#      repeat the pass with a two-stage (main + residual) lookup

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from gptqmodel_torch.conv1d import is_conv1d
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch

from ..looper.named_module import NamedModule
from ..quantization.config import VPTQConfig
from ..utils.fallback import should_use_fallback
from ..utils.logger import setup_logger
from ..utils.p2p import safe_move_to
from ..utils.quant_metrics import relative_error_from_energies
from ..utils.torch_linalg import cholesky_upper
from ..utils.vptq import (
    vptq_group_for_column,
    vptq_group_setting,
    vptq_index_bits,
    vptq_outlier_enabled,
    vptq_weight_is_finite,
)
from .device_order import ordered_partial_devices as _ordered_partial_devices
from .gptq import _propagate_block_error, gather_symmetric_permutation
from .quantizer import _neutralize_dead_columns


log = setup_logger()

_HESSIAN_DTYPE = torch.float64
_DISTANCE_CHUNK_BYTES = 256 * 1024 * 1024
_LOSS_CHUNK_BYTES = 64 * 1024 * 1024
# Worst-case factor on the screening error bound. The bound is derived from the
# operand magnitudes and covers the two compared scores; the factor absorbs the
# epilogue rounding and accumulation-order differences.
_DISTANCE_ERROR_SLACK = 8.0
# Byte budget for one tile of the direct-difference pass. A direct comparison
# materializes one `vector_len`-wide difference per candidate pair, so its tile
# is smaller than the screen's.
_EXACT_DISTANCE_CHUNK_BYTES = 64 * 1024 * 1024
# Work bound (`rows * centroids * vector_len`) below which the assignment is
# decided by direct differences over the whole problem. Both regimes below are
# exact and both return a direct residual; the bound only chooses the cheaper
# shape of the same arithmetic.
#
# It exists because the sequential quantization pass assigns once per column,
# thousands of times per layer, and each of those assignments covers only a few
# hundred thousand vector elements. The screened form needs one host read per
# chunk to learn whether any row must be re-decided, and that read drains the
# device pipeline the loop otherwise keeps full. A direct comparison needs no
# read, but it costs `vector_len` difference and square terms per pair instead of
# one fused dot product, so it only wins while the problem is small. Codebook
# fits stay far above this bound: they compare hundreds of millions of pairs and
# can afford the single host read.
_EXACT_ASSIGN_WORK = 1 << 22
_EPS = 1e-12


@dataclass(frozen=True)
class _SegmentPlan:
    """Bucket metadata shared by every reduction over one assignment.

    A k-means iteration reduces the same assignment more than once: the
    weighted vector sum and the weight sum see identical buckets, so the stable
    sort, ``bincount`` and non-empty mask only have to be computed once per
    iteration. ``order`` is ``None`` for an empty assignment, which needs no
    sorting and produces all-zero buckets.
    """

    num_buckets: int
    order: Optional[torch.Tensor]
    nonzero: Optional[torch.Tensor]
    lengths: Optional[torch.Tensor]


def _segment_plan(num_buckets: int, index: torch.Tensor) -> _SegmentPlan:
    """Sort ``index`` by bucket once and cache what the reductions need."""

    if index.numel() == 0:
        return _SegmentPlan(
            num_buckets=num_buckets, order=None, nonzero=None, lengths=None
        )

    counts = torch.bincount(index, minlength=num_buckets)
    nonzero = counts > 0
    return _SegmentPlan(
        num_buckets=num_buckets,
        order=torch.argsort(index, stable=True),
        nonzero=nonzero,
        lengths=counts[nonzero],
    )


def _segment_sum_with_plan(plan: _SegmentPlan, source: torch.Tensor) -> torch.Tensor:
    """Sum ``source`` rows into the plan's buckets, in the plan's fixed order."""

    result = torch.zeros(
        (plan.num_buckets, *source.shape[1:]),
        dtype=source.dtype,
        device=source.device,
    )
    if plan.order is None:
        return result

    sorted_source = source.index_select(0, plan.order)
    # A float32 reduction over a whole bucket loses low bits, so accumulate in
    # float64 and round once at the end. The result is still a fixed-order
    # reduction.
    totals = torch.segment_reduce(sorted_source.double(), "sum", lengths=plan.lengths)
    result[plan.nonzero] = totals.to(source.dtype)
    return result


def _deterministic_segment_sum(
    num_buckets: int,
    index: torch.Tensor,
    source: torch.Tensor,
) -> torch.Tensor:
    """Sum ``source`` rows into ``num_buckets`` buckets, deterministically.

    ``index_add_`` reduces with floating-point atomics on CUDA and HIP, so the
    summation order — and therefore the low bits of every Lloyd codebook —
    changes from run to run. VPTQ's sequential column pass amplifies that noise
    into a different checkpoint for the same seed and calibration (issue
    #4137).

    Sort the rows by bucket, then reduce each contiguous bucket with
    ``torch.segment_reduce``. The stable sort fixes the row order, and
    ``segment_reduce`` is a per-segment reduction kernel with no floating-point
    atomics, so the summation order is fixed and repeated runs are bitwise
    identical. A cumulative sum is not an option: ``torch.cumsum`` over a
    floating-point CUDA tensor is itself nondeterministic (issue #4224).
    This is deliberately local: ``torch.use_deterministic_algorithms`` is a
    process-global switch, and quantization runs on a device worker pool, so
    enabling it around this call would also re-route a concurrent worker's
    kernels and can raise for an op that has no deterministic implementation.
    """

    # One reduction builds the plan locally. Callers that reduce the same
    # assignment several times build it once and reuse it (_segment_plan).
    return _segment_sum_with_plan(_segment_plan(num_buckets, index), source)


def _matrix_to_vectors(data: torch.Tensor, vector_len: int) -> Tuple[torch.Tensor, int]:
    """Split a `[rows, cols]` matrix into `vector_len`-sized vectors along rows.

    Each input column becomes `ceil(rows / vector_len)` vectors, zero-padded at
    the end. Returns `(vectors, padded_rows)`.
    """

    rows, cols = data.shape
    pad = (-rows) % vector_len
    if pad:
        data = torch.cat(
            [data, torch.zeros((pad, cols), dtype=data.dtype, device=data.device)],
            dim=0,
        )
    vectors = data.permute(1, 0).reshape(cols, -1, vector_len).reshape(-1, vector_len)
    return vectors, rows + pad


def _vectors_to_matrix(vectors: torch.Tensor, cols: int, padded_rows: int, rows: int) -> torch.Tensor:
    """Inverse of :func:`_matrix_to_vectors`; drops the zero padding rows."""

    data = vectors.reshape(cols, padded_rows // vectors.shape[-1], vectors.shape[-1])
    data = data.permute(1, 0, 2).reshape(padded_rows, cols)
    return data[:rows]


def _row_component_scales(
    row_scale: torch.Tensor, vector_len: int, columns: int
) -> torch.Tensor:
    """Per-vector component scales for row-normalized vectors.

    Each matrix column becomes ``ceil(rows / vector_len)`` vectors whose
    components are consecutive output rows, so every vector repeats the
    row-scale block of its row range.
    """

    row_blocks, _ = _matrix_to_vectors(row_scale.unsqueeze(1), vector_len)
    return row_blocks.repeat(columns, 1)


_ScreenOperands = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float, torch.Tensor]
_ScreenCache = Dict[Tuple[torch.Tensor, torch.dtype], _ScreenOperands]


def _screen_setup(
    centroids: torch.Tensor,
    data: torch.Tensor,
) -> _ScreenOperands:
    """Prepare the mean-shifted screen and its rounding bound for a codebook.

    The screen is the expanded form `||c||^2 - 2 x.c`, which is what keeps a
    large codebook affordable, but both of its terms are as large as the
    operands and they cancel. The omitted `||x||^2` is constant per row, so the
    component shared by a row and its neighbours adds nothing to the argmin and
    can be removed before the product by shifting both operands by one
    reference `m`:

        ||x - c||^2 - ||x - m||^2 = ||c - m||^2 - 2 (x - m).(c - m)

    What is left is of the order of the codebook spread rather than the weight
    magnitude, so the quantities that cancel are the small ones.

    A shifted product is still not proof of the winner: its rounding error
    grows with the operand magnitudes, so a row whose best score does not
    clear the runner-up by the bound below is re-decided from direct
    differences. With `2 ||x'|| ||c'|| <= ||x'||^2 + ||c'||^2` (AM-GM) the
    error of a score gap is affine in `||x'||^2` and in the largest
    `||c'||^2`, so no square root and no per-row codebook norm are needed:

        gap_error <= error_slope * (||x'||^2 + max ||c'||^2)

    The screen accumulates in the row dtype's wide float (float32 for the
    float16/bfloat16 codebooks VPTQ stores) because the true gap between two
    stored centroids is at least one storage ULP, about `2^-11` relative, while
    a shifted float32 product over `vector_len` terms rounds at about
    `vector_len * 2^-24` relative. Centering is what buys that margin: without
    it the row component dominates and even a float64 screen lets a one-ULP
    neighbour win.

    Returns `(shifted_centroids_transposed, centroid_norms, reference,
    error_slope, centroid_norm_max)`.
    """

    wide = _screen_dtype(centroids, data)
    centroids = centroids.to(wide)
    reference = centroids.mean(dim=0)
    shifted = centroids - reference
    centroid_norms = (shifted * shifted).sum(dim=1)
    centroid_norm_max = centroid_norms.abs().max().clamp_min(0)
    dim = centroids.shape[1]
    # One score rounds `dim` dot products and `dim` squared terms; two scores
    # are compared, and the slack absorbs the epilogue and accumulation-order
    # differences.
    error_slope = (
        _DISTANCE_ERROR_SLACK * float(torch.finfo(wide).eps) * (dim + 2)
    )
    return shifted.t(), centroid_norms, reference, error_slope, centroid_norm_max


def _screen_dtype(centroids: torch.Tensor, data: torch.Tensor) -> torch.dtype:
    """Wide float the screening product accumulates in.

    VPTQ stores codebooks in float16/bfloat16 and quantizes float32 columns, so
    float32 covers those without widening the score block to eight bytes. A
    float64 codebook or row (direct callers, tests) keeps float64 so the screen
    does not become the narrowest operand.
    """

    if centroids.dtype == torch.float64 or data.dtype == torch.float64:
        return torch.float64
    return torch.float32


def _screen_tolerance(
    shifted_rows: torch.Tensor,
    error_slope: float,
    centroid_norm_max: torch.Tensor,
) -> torch.Tensor:
    """Rounding-error bound on the screen gap of `shifted_rows`.

    `shifted_rows` is already offset by the codebook reference, which is what
    makes `||x'||^2` here the magnitude the screen actually multiplies.
    """

    shifted_norm = shifted_rows.square().sum(dim=1)
    return torch.add(
        error_slope * centroid_norm_max, shifted_norm, alpha=error_slope
    )


def _exact_assign(
    rows: torch.Tensor,
    centroids: torch.Tensor,
    *,
    chunk_bytes: int,
    component_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Nearest centroid by direct float64 differences.

    `sum((x - c)^2)` has no large term that cancels, so an exact codebook entry
    beats a one-ULP neighbour and a true tie resolves to the lowest index.
    Row and candidate tiles are both bounded by `chunk_bytes`, so neither a wide
    codebook nor a tall input can allocate `rows x centroids x vector_len` at
    once. Component scales measure distances in the original weight space.

    Returns `(index, squared_distance)`. The distance is the selected tile's
    minimum, so a caller that needs a residual gets it without a second pass and
    without adding a constant back into a cancelled score. It is float64, like
    the differences it came from.
    """

    num_rows, dim = rows.shape
    num_centroids = centroids.shape[0]
    if num_centroids < 1:
        raise ValueError("VPTQ: assignment needs at least one centroid.")

    # One candidate pair materializes a float64 difference of `dim` elements,
    # its square and the float64 distance reduced from that.
    pair_bytes = max(1, dim * 8 * 2 + 8)
    candidates = min(num_centroids, max(1, chunk_bytes // (num_rows * pair_bytes)))
    rows_per_tile = min(
        num_rows, max(1, chunk_bytes // max(1, candidates * pair_bytes))
    )

    selected = torch.empty(num_rows, dtype=torch.int64, device=rows.device)
    distance_out = torch.empty(num_rows, dtype=torch.float64, device=rows.device)
    for row_start in range(0, num_rows, rows_per_tile):
        row_end = min(row_start + rows_per_tile, num_rows)
        wide_rows = rows[row_start:row_end].to(torch.float64)
        scale = None if component_scale is None else component_scale[row_start:row_end].double()
        tile_selected = None
        tile_best = None
        for start in range(0, num_centroids, candidates):
            end = min(start + candidates, num_centroids)
            difference = (
                wide_rows.unsqueeze(1) - centroids[start:end].to(torch.float64).unsqueeze(0)
            )
            if scale is not None:
                difference.mul_(scale.unsqueeze(1))
            distance = difference.square_().sum(dim=2)
            del difference
            best_distance, best_index = distance.min(dim=1)
            best_index = best_index + start
            del distance
            if tile_selected is None:
                tile_selected = best_index
                tile_best = best_distance
            else:
                # A smaller distance wins; an equal one keeps the smaller index,
                # so a true tie resolves to the lowest codebook entry.
                closer = (best_distance < tile_best) | (
                    (best_distance == tile_best) & (best_index < tile_selected)
                )
                tile_selected = torch.where(closer, best_index, tile_selected)
                tile_best = torch.where(closer, best_distance, tile_best)
                del closer
            del best_distance, best_index
        selected[row_start:row_end] = tile_selected
        distance_out[row_start:row_end] = tile_best
        del wide_rows, tile_selected, tile_best
    return selected, distance_out


def _chunked_assign(
    data: torch.Tensor,
    centroids: torch.Tensor,
    *,
    chunk_bytes: int = _DISTANCE_CHUNK_BYTES,
    screen_cache: Optional[_ScreenCache] = None,
    component_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Assign each row of `data` to its nearest centroid.

    Returns `(assignment, squared_distance_to_assigned_centroid)`.

    The screen is the expanded squared distance `||c||^2 - 2 x.c`. It keeps a
    large codebook affordable, but its terms are as large as the operands and
    they cancel: when the component shared by a row and its neighbours is much
    larger than the distance between two candidates, scores that differ in
    exact arithmetic round to the same value, so an exact codebook match could
    lose to a neighbour one ULP away. Summing `||x||^2` back into that
    cancelled value also let the reported residual go negative and disagree
    with the stored codebook entry.

    Both are fixed where the distance is computed, not in the loss:

    * Both operands are shifted by the codebook mean, as in
      :func:`_screen_setup`, which removes the shared component before the
      product while leaving the argmin unchanged.
    * The screen accumulates in a wide float and a row whose winner does not
      clear the runner-up by the derived error bound is re-decided by
      :func:`_exact_assign` from direct differences against the whole codebook.
      That removes the last rounding step between a stored centroid and a
      duplicate or a one-ULP neighbour, and it is what makes the exact match win
      even when the codebook also holds far-away outliers.

    The residual is always the direct difference at the selected centroid, so
    it agrees with the stored index and, as a sum of squares, cannot be
    negative. `min(dim=)` documents that a tie resolves to the lowest index.
    """

    num_rows = data.shape[0]
    num_centroids = centroids.shape[0]
    if num_centroids < 1:
        raise ValueError("VPTQ: assignment needs at least one centroid.")

    # Small problems are decided outright by direct differences, which needs no
    # host read. See `_EXACT_ASSIGN_WORK` for why that matters to the caller
    # that assigns once per column.
    exact_bytes = min(chunk_bytes, _EXACT_DISTANCE_CHUNK_BYTES)
    if component_scale is not None or num_rows * num_centroids * data.shape[1] <= _EXACT_ASSIGN_WORK:
        assignment, distance = _exact_assign(
            data, centroids, chunk_bytes=exact_bytes, component_scale=component_scale,
        )
        # The distance is accumulated in float64, then stored in the row dtype
        # like every other residual this function returns.
        return assignment, distance.to(data.dtype)

    # One score entry is a wide float, so the byte budget is the same as the
    # former expanded block.
    screen_dtype = _screen_dtype(centroids, data)
    rows_per_chunk = max(
        1, chunk_bytes // max(1, num_centroids * torch.finfo(screen_dtype).bits // 8)
    )

    cache_key = (centroids, data.dtype)
    screen = screen_cache.get(cache_key) if screen_cache is not None else None
    if screen is None:
        screen = _screen_setup(centroids, data)
        if screen_cache is not None:
            screen_cache[cache_key] = screen
    shifted_centroids_t, centroid_norms, reference, error_slope, centroid_norm_max = screen

    assignment = torch.empty(num_rows, dtype=torch.int64, device=data.device)
    residual = torch.empty(num_rows, dtype=data.dtype, device=data.device)

    for start in range(0, num_rows, rows_per_chunk):
        end = min(start + rows_per_chunk, num_rows)
        block = data[start:end]
        shifted_block = block.to(screen_dtype) - reference
        # `||c||^2 - 2 x.c` is the expanded squared distance minus `||x||^2`.
        # The omitted term is constant per row, so it cannot change the argmin,
        # but the returned residual must be a true distance, which
        # `_direct_residual` guarantees without the cancellation.
        #
        # `addmm` fuses the scaling and the subtraction into the product's
        # epilogue, so only one chunk-sized score is live instead of the matmul
        # result, its `-2 *` product and their difference. `alpha=-2.0` is a
        # power of two, so the fused form is bitwise identical to the expanded
        # one.
        # The FP32 error bound assumes that autocast cannot narrow this score.
        score = torch.empty((end - start, num_centroids), dtype=screen_dtype, device=data.device)
        torch.addmm(
            centroid_norms.unsqueeze(0),
            shifted_block,
            shifted_centroids_t,
            alpha=-2.0,
            out=score,
        )
        best_score, best_index = score.min(dim=1)
        # Blanking the winner in place reads the runner-up without a second
        # score block. Any other centroid scores no better than the runner-up,
        # so a gap wider than the bound decides the row.
        score.scatter_(1, best_index.unsqueeze(1), float("inf"))
        runner_up = score.min(dim=1).values
        tolerance = _screen_tolerance(shifted_block, error_slope, centroid_norm_max)
        ambiguous = (runner_up - best_score) <= tolerance
        del runner_up, score, tolerance, best_score

        # Only the rows the screen cannot separate pay for the exact pass. The
        # ambiguity mask is per row, so its index list is a chunk-row vector
        # rather than a scan of the `rows x centroids` score block, which would
        # cost more than the screen itself. A flagged row is then re-decided
        # against every centroid in float64: that needs no band and cannot lose
        # a one-ULP neighbour.
        #
        # The `any()` test is what keeps the common case cheap. It costs a
        # single scalar read, while materializing the index list of an empty
        # mask forces the whole pipeline to drain — and this function runs once
        # per column during the sequential quantization pass.
        if ambiguous.any():
            flagged = ambiguous.nonzero().squeeze(1)
            best_index[flagged] = _exact_assign(
                block.index_select(0, flagged),
                centroids,
                chunk_bytes=exact_bytes,
            )[0]
            del flagged
        assignment[start:end] = best_index
        residual[start:end] = _direct_residual(
            block, centroids, best_index, chunk_bytes=exact_bytes
        )
        del best_index, ambiguous, shifted_block
    return assignment, residual


def _direct_residual(
    rows: torch.Tensor,
    centroids: torch.Tensor,
    index: torch.Tensor,
    *,
    chunk_bytes: Optional[int] = None,
) -> torch.Tensor:
    """Squared distance from every row to its selected centroid, directly.

    `(x - c)^2` has no cancelling term and cannot be negative, unlike the
    expanded screen with the omitted `||x||^2` added back to it. Row tiles keep
    the two `rows x dim` intermediates inside `chunk_bytes` when the caller
    passes the budget it also gave the assignment.
    """

    wide = torch.float32 if rows.dtype in (torch.float16, torch.bfloat16) else rows.dtype
    num_rows, dim = rows.shape
    if chunk_bytes is None:
        tile = num_rows
    else:
        # The difference and its square are both live for one element each.
        tile = max(1, chunk_bytes // max(1, dim * torch.finfo(wide).bits // 4))
        tile = min(tile, num_rows)
    residual = torch.empty(num_rows, dtype=wide, device=rows.device)
    for start in range(0, num_rows, tile):
        end = min(start + tile, num_rows)
        difference = rows[start:end].to(wide) - centroids.index_select(
            0, index[start:end]
        ).to(wide)
        residual[start:end] = difference.square().sum(dim=1)
        del difference
    return residual


def _subtract_rank_one_update(
    trailing: torch.Tensor,
    error: torch.Tensor,
    factor_row: torch.Tensor,
    buffer: torch.Tensor,
) -> None:
    """Subtract a rank-one update in place without a per-column temporary.

    ``error`` has shape ``(rows, 1)`` and ``factor_row`` is the matching
    inverse-factor row. For a K=1 product every output element is a single
    multiply, so the broadcast form rounds identically to ``torch.mm``. The
    product is written into a reusable buffer before the subtraction, which
    keeps the arithmetic bit-identical while avoiding one allocation per
    column.
    """

    rows, width = trailing.shape
    product = buffer[: rows * width].view(rows, width)
    torch.mul(error, factor_row, out=product)
    trailing.sub_(product)


def _weighted_kmeans(
    data: torch.Tensor,
    num_centroids: int,
    weights: Optional[torch.Tensor] = None,
    *,
    iters: int,
    tol: float,
    seed: int,
    component_scale: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reproducible weighted k-means (Lloyd) on `[num_vectors, vector_len]`.

    ``component_scale``, when given, is the per-vector per-component scale of
    the stored weight space. Both assignment and the centroid update minimize
    the scaled squared error: each vector component is weighted by
    ``weights * component_scale ** 2``, so a component whose bucket total is
    non-positive keeps its previous centroid.

    The centroid update reduces with
    :func:`_deterministic_segment_sum`, so repeated runs with the same inputs and
    seed produce a bitwise-identical codebook on the same device. Cross-vendor
    results are not bit-identical: `randperm` draws from each device's own RNG
    stream, and CUDA and ROCm streams differ.

    Always returns exactly `num_centroids` rows so the packed codebook keeps
    the size declared by the configuration. When there are fewer vectors than
    requested centroids (small layers with large codebooks), the missing
    entries are initialized as duplicates of existing vectors; they receive no
    assignments because ties resolve to the lowest index, so every vector ends
    up with its own centroid and the reconstruction is exact.
    """

    num_rows = data.shape[0]
    if num_centroids < 1:
        raise ValueError("VPTQ: k-means needs at least one vector.")

    generator = torch.Generator(device=data.device)
    generator.manual_seed(int(seed))
    permutation = torch.randperm(num_rows, generator=generator, device=data.device)
    if num_centroids <= num_rows:
        init_index = permutation[:num_centroids]
    else:
        repeats = (num_centroids + num_rows - 1) // num_rows
        init_index = permutation.repeat(repeats)[:num_centroids]
    centroids = data[init_index].clone()

    if weights is None:
        weights = torch.ones(num_rows, dtype=data.dtype, device=data.device)
    else:
        weights = weights.to(dtype=data.dtype, device=data.device)

    assignment = None
    previous_inertia = None
    for _ in range(max(1, int(iters))):
        if component_scale is None:
            assignment, residual = _chunked_assign(data, centroids)
        else:
            assignment, residual = _chunked_assign(
                data, centroids, component_scale=component_scale
            )
        inertia = (residual.double() * weights.double()).sum()

        # Both reductions cover the same assignment, so the stable sort, bucket
        # lengths and non-empty mask are built once and shared. Computing them
        # twice per Lloyd iteration was pure duplicated work, and the
        # reduction order (and therefore the codebook bits) is unchanged.
        plan = _segment_plan(num_centroids, assignment)
        if component_scale is None:
            counts = _segment_sum_with_plan(plan, weights)
            empty = counts <= 0
            # The centroid is the weighted mean `sum(w * x) / sum(w)`, so a
            # non-empty bucket must divide by its own total weight even when
            # that total is tiny. Clamping the divisor to `_EPS` kept the true
            # weighted sum but inflated the denominator: a bucket holding one
            # sample of weight `1e-14` became `1e-14 * x / 1e-12 = 0.01 * x`.
            # Only a bucket with a non-positive total has no mean; it keeps
            # its old centroid.
            divisor = torch.where(empty, torch.ones_like(counts), counts)
            # Subnormal weight totals would underflow `w * x` to zero before
            # the division could cancel the scale. Rescale only those buckets,
            # by the same factor on both the products and the divisor, so the
            # mean is unchanged while the arithmetic stays in the normal
            # range. The reciprocal is bounded by the dtype maximum so a
            # subnormal total cannot produce `inf`. Every other bucket keeps
            # factor 1, and multiplying by an exact 1.0 leaves its previous
            # bits unchanged.
            tiny = ~empty & (counts < torch.finfo(counts.dtype).tiny)
            if bool(tiny.any()):
                factor = torch.where(
                    tiny,
                    divisor.reciprocal().clamp(max=torch.finfo(counts.dtype).max),
                    torch.ones_like(counts),
                )
                weighted = data * (weights * factor[assignment]).unsqueeze(1)
                divisor = divisor * factor
            else:
                weighted = data * weights.unsqueeze(1)
            sums = _segment_sum_with_plan(plan, weighted)
            updated = sums / divisor.unsqueeze(1)
            centroids = torch.where(empty.unsqueeze(1), centroids, updated)
        else:
            # The stored-weight objective weights each component of each
            # vector by `weights * component_scale ** 2`, so every component
            # has its own bucket total. A component with no positive total
            # (for example a padded row or a zero row scale) keeps its old
            # centroid. The same tiny-total rescaling applies per component.
            scale = component_scale.to(dtype=data.dtype, device=data.device)
            component_weights = weights.unsqueeze(1) * scale.square()
            counts = _segment_sum_with_plan(plan, component_weights)
            empty = counts <= 0
            divisor = torch.where(empty, torch.ones_like(counts), counts)
            tiny = ~empty & (counts < torch.finfo(counts.dtype).tiny)
            if bool(tiny.any()):
                factor = torch.where(
                    tiny,
                    divisor.reciprocal().clamp(max=torch.finfo(counts.dtype).max),
                    torch.ones_like(counts),
                )
                weighted = data * (component_weights * factor[assignment])
                divisor = divisor * factor
            else:
                weighted = data * component_weights
            sums = _segment_sum_with_plan(plan, weighted)
            updated = sums / divisor
            centroids = torch.where(empty, centroids, updated)

        # Enqueue the independent centroid update before waiting for inertia.
        inertia = float(inertia.item())
        if previous_inertia is not None:
            denominator = max(abs(previous_inertia), _EPS)
            if abs(previous_inertia - inertia) <= tol * denominator:
                break
        previous_inertia = inertia

    return centroids, assignment


@dataclass
class VPTQQuantResult:
    """Per-module VPTQ codebooks and indices.

    Dictionary keys follow the VPTQ group layout: key `0` is the outlier
    codebook (when enabled), keys `1..group_num` are the non-outlier groups.
    """

    centroids: Dict[int, Optional[torch.Tensor]] = field(default_factory=dict)
    indices: Dict[int, Optional[torch.Tensor]] = field(default_factory=dict)
    res_centroids: Dict[int, Optional[torch.Tensor]] = field(default_factory=dict)
    res_indices: Dict[int, Optional[torch.Tensor]] = field(default_factory=dict)
    weight_scale: Optional[torch.Tensor] = None
    weight_bias: Optional[torch.Tensor] = None
    perm: Optional[torch.Tensor] = None
    outlier_size: int = 0
    group_size: int = 0
    group_num: int = 0
    index_bits: int = 0
    res_index_bits: int = 0
    stats: Dict[str, Any] = field(default_factory=dict)
    quantized_weight: Optional[torch.Tensor] = None


class VPTQ:
    """Torch VPTQ quantizer for a single `nn.Linear` or `Conv1D` module."""

    def __init__(self, module: nn.Module, qcfg: Optional[VPTQConfig] = None):
        self.qcfg = qcfg if qcfg is not None else VPTQConfig()

        if isinstance(module, NamedModule):
            self._named_module = module
            self.layer = module.module
            self.name = module.name
        else:
            self._named_module = None
            self.layer = module
            self.name = getattr(module, "name", module.__class__.__name__)

        self._validate_module(self.layer)

        weight = self.layer.weight
        if is_conv1d(self.layer):
            # Conv1D stores `(in_features, out_features)`.
            rows, columns = weight.shape[1], weight.shape[0]
        else:
            rows, columns = weight.shape[0], weight.shape[1]
        self.rows = rows
        self.columns = columns

        self.dev = weight.device
        self.nsamples = 0
        self.fwd_counter = 0

        self.lock = threading.Lock()
        self.H2: Optional[torch.Tensor] = None
        self._device_hessian_partials: Dict[torch.device, torch.Tensor] = {}
        self._device_sample_counts: Dict[torch.device, int] = {}
        # Samples already folded into `H2` by a previous materialization.
        self._materialized_samples = 0

        self.fallback = getattr(self.qcfg, "fallback", None)
        self.fallback_used = False
        self.expected_nsamples: Optional[float] = None
        self.quant_result: Optional[VPTQQuantResult] = None

    @staticmethod
    def _validate_module(module: nn.Module) -> None:
        if not (isinstance(module, nn.Linear) or is_conv1d(module)):
            raise ValueError(
                f"VPTQ supports only `nn.Linear` and `transformers.Conv1D` layers, got "
                f"`{module.__class__.__name__}`: the VPTQ runtime reconstructs a dense linear "
                "weight and cannot preserve convolutional semantics."
            )

    def free(self) -> None:
        self.H2 = None
        self._materialized_samples = 0
        self._device_hessian_partials.clear()
        self._device_sample_counts.clear()

    @torch.no_grad()
    def add_batch(self, inp: torch.Tensor, out: Optional[torch.Tensor] = None) -> None:
        """Accumulate `H = sum(x^T x)` for one calibration batch."""

        del out
        if inp.dim() == 0:
            raise ValueError("VPTQ.add_batch expects an input with at least one dimension.")
        if inp.shape[-1] != self.columns:
            raise ValueError(
                f"VPTQ.add_batch expected {self.columns} input features, "
                f"got {inp.shape[-1]}."
            )
        inp = inp.reshape(-1, self.columns).t()

        dev = inp.device
        batch_tokens = inp.shape[1]
        inp = inp.to(dtype=_HESSIAN_DTYPE)

        with self.lock:
            self.fwd_counter += 1
            partial = self._device_hessian_partials.get(dev)
            if partial is None:
                partial = torch.zeros((self.columns, self.columns), dtype=_HESSIAN_DTYPE, device=dev)
                self._device_hessian_partials[dev] = partial
            partial.addmm_(inp, inp.t(), beta=1.0, alpha=1.0)
            self._device_sample_counts[dev] = self._device_sample_counts.get(dev, 0) + batch_tokens
            self.nsamples += batch_tokens

    def materialize_hessian(self, target_device: Optional[torch.device] = None) -> torch.Tensor:
        """Merge per-device partials into `H = mean(x^T x)` on `target_device`."""

        if target_device is None:
            target_device = self.dev
        target_device = torch.device(target_device)

        pending_samples = sum(self._device_sample_counts.values())
        total_samples = self._materialized_samples + pending_samples
        if total_samples == 0:
            self.H2 = torch.zeros(
                (self.columns, self.columns), dtype=_HESSIAN_DTYPE, device=target_device
            )
            self.nsamples = 0
            return self.H2

        # A repeat materialization with no new batches returns the existing
        # Hessian unchanged instead of clearing the statistics.
        if pending_samples == 0:
            if self.H2 is not None:
                self.nsamples = self._materialized_samples
                # The cached Hessian is a read-only view of the statistics, so
                # an explicit target device is honoured by moving the result
                # rather than by relocating the cached state. A caller that
                # inspects on CPU and then quantizes on GPU must not receive
                # host data.
                if self.H2.device == target_device and self.H2.dtype == _HESSIAN_DTYPE:
                    return self.H2
                return safe_move_to(self.H2, target_device, dtype=_HESSIAN_DTYPE)
            self._materialized_samples = 0
            total_samples = 0
            self.H2 = torch.zeros(
                (self.columns, self.columns), dtype=_HESSIAN_DTYPE, device=target_device
            )
            self.nsamples = 0
            return self.H2

        # Rebuild the unnormalized sum from the previously materialized mean so
        # batches captured after a materialization extend it rather than
        # replacing it.
        if self._materialized_samples and self.H2 is not None:
            merged = safe_move_to(self.H2, target_device, dtype=_HESSIAN_DTYPE)
            # `H2` is a mean, so scale it back to the sample sum before adding
            # the new partials; the final divide renormalizes over all samples.
            merged = merged * float(self._materialized_samples)
        else:
            self._materialized_samples = 0
            merged = torch.zeros((self.columns, self.columns), dtype=_HESSIAN_DTYPE, device=target_device)
        for dev in _ordered_partial_devices(self._device_hessian_partials):
            partial = self._device_hessian_partials.pop(dev)
            if partial.device == target_device and partial.dtype == _HESSIAN_DTYPE:
                merged.add_(partial)
            else:
                # Partials are keyed by the device that captured them, so this
                # is a cross-device move. On an asymmetric ROCm peer topology a
                # direct copy segfaults, so route it through the helper; it is
                # an ordinary dtype cast when the devices already match.
                merged.add_(
                    safe_move_to(partial, target_device, dtype=_HESSIAN_DTYPE)
                )
            del partial

        merged.div_(float(total_samples))
        self.H2 = merged
        self.nsamples = total_samples
        self._materialized_samples = total_samples
        self._device_sample_counts.clear()
        return self.H2

    def adopt_hessian_from(self, leader: "VPTQ") -> None:
        """Replace this task's Hessian with a private copy of ``leader``'s.

        Sibling projections of one ``:in=<tag>`` group see the same activation
        tensor, so their float64 means are bitwise identical.  The leader's
        partials are folded into ``H2`` first, and the copy stays independent
        because ``quantize_weight(..., owns_hessian=True)`` normalizes the
        buffer in place.
        """

        if leader is self:
            return
        if leader.columns != self.columns:
            raise ValueError(
                f"VPTQ: cannot share Hessian from `{leader.name}` ({leader.columns} columns) "
                f"with `{self.name}` ({self.columns} columns)."
            )

        source = leader.materialize_hessian(self.dev)
        with leader.lock:
            nsamples = leader.nsamples
            fwd_counter = leader.fwd_counter
            materialized_samples = leader._materialized_samples
            copy = safe_move_to(
                source.detach(),
                self.dev,
                dtype=_HESSIAN_DTYPE,
                copy=True,
            )

        with self.lock:
            self.H2 = copy
            self.nsamples = nsamples
            self.fwd_counter = fwd_counter
            self._materialized_samples = materialized_samples
            self._device_hessian_partials.clear()
            self._device_sample_counts.clear()

    def _layer_weight(self) -> torch.Tensor:
        weight = self.layer.weight.data
        if is_conv1d(self.layer):
            weight = weight.t()
        return weight.float()

    def _target_dtype(self) -> torch.dtype:
        layer = getattr(self, "layer", None)
        dtype = layer.weight.data.dtype if layer is not None else torch.float32
        if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            dtype = torch.float32
        return dtype

    @staticmethod
    def _hessian_is_usable(hessian: torch.Tensor) -> bool:
        """Report whether the Hessian holds any calibration information."""

        finite = vptq_weight_is_finite(hessian)
        nonzero_diagonal = torch.diagonal(hessian).abs().sum() > 0.0
        return finite and bool(nonzero_diagonal)

    @torch.no_grad()
    def quantize(self) -> Tuple[VPTQQuantResult, float, float]:
        """Run VPTQ and return `(result, duration_seconds, hessian_weighted_loss)`."""

        start = time.time()
        hessian = self.materialize_hessian(self.dev)
        weight = self._layer_weight().to(self.dev)
        # Transfer ownership of the Hessian: `quantize_weight` normalizes the
        # buffer in place, and the quantizer must not keep a second reference
        # alive for the duration of the pass.
        self.free()
        result, loss = self.quantize_weight(weight, hessian, owns_hessian=True)
        duration = time.time() - start
        result.stats["loss"] = loss
        result.stats["nsamples"] = self.nsamples
        result.stats["duration"] = duration
        self.quant_result = result
        return result, duration, loss

    @torch.no_grad()
    def quantize_weight(
        self,
        weight: torch.Tensor,
        hessian: torch.Tensor,
        target_dtype: Optional[torch.dtype] = None,
        *,
        owns_hessian: bool = False,
    ) -> Tuple[VPTQQuantResult, float]:
        """Quantize `weight` (`[out_features, in_features]`) with `hessian`.

        When `owns_hessian` is true the caller transfers ownership of a
        same-device, `_HESSIAN_DTYPE` buffer that is no longer needed after
        this call. The quantizer then normalizes it in place instead of
        allocating a private copy, which removes one `n x n` float64 temporary
        at the peak for large layers.
        """

        qcfg = self.qcfg
        device = weight.device
        rows, columns = weight.shape
        vector_lens = [int(item) for item in qcfg.vector_lens]
        num_centroids = [int(item) for item in qcfg.num_centroids]
        num_res_centroids = [int(item) for item in qcfg.num_res_centroids]
        target_dtype = target_dtype if target_dtype is not None else self._target_dtype()
        self.fallback_used = False
        if not vptq_weight_is_finite(weight):
            raise ValueError(
                f"VPTQ: `{self.name}` weight contains non-finite values."
            )
        if not vptq_weight_is_finite(hessian):
            raise ValueError(
                f"VPTQ: `{self.name}` Hessian contains non-finite values."
            )

        outlier_size, group_size, group_num = vptq_group_setting(
            columns,
            npercent=qcfg.npercent,
            group_size=qcfg.group_size,
            group_num=qcfg.group_num,
            enable_outlier=vptq_outlier_enabled(
                npercent=qcfg.npercent,
                outlier_vector_len=vector_lens[0],
                outlier_num_centroids=num_centroids[0],
            ),
        )
        self._outlier_size = outlier_size
        self._group_size = group_size

        owns_hessian = (
            owns_hessian
            and hessian.device == device
            and hessian.dtype == _HESSIAN_DTYPE
        )
        if not owns_hessian:
            hessian = hessian.to(device=device, dtype=_HESSIAN_DTYPE).clone()
        if not self._hessian_is_usable(hessian):
            # A module that never received calibration traffic has no Hessian at
            # all. The per-column rule for dead channels would zero the whole
            # weight matrix and silently destroy the layer, so degrade to plain
            # vector quantization instead.
            log.warn(
                f"VPTQ: `{self.name}` has no usable Hessian (samples={self.nsamples}); "
                "using the Hessian-free vector quantization fallback."
            )
            hessian = torch.eye(columns, dtype=_HESSIAN_DTYPE, device=device)
            self.fallback_used = True
        elif should_use_fallback(self.fallback, float(self.nsamples), self.expected_nsamples):
            log.warn(
                f"VPTQ: `{self.name}` observed `{self.nsamples}` calibration tokens, below the "
                "configured `fallback` threshold; using the Hessian-free vector quantization fallback."
            )
            hessian = torch.eye(columns, dtype=_HESSIAN_DTYPE, device=device)
            self.fallback_used = True

        weight_original = weight.clone()
        dead = _neutralize_dead_columns(hessian, weight_original)
        weight = weight_original

        mean_diag = torch.diagonal(hessian).mean()
        hessian_scale = torch.where(
            mean_diag > 0, mean_diag, torch.ones_like(mean_diag)
        )
        if owns_hessian:
            hessian.div_(hessian_scale)
        else:
            hessian = hessian / hessian_scale

        weight_scale = None
        weight_bias = None
        assignment_row_scale = None
        if qcfg.enable_norm:
            norm_dim = int(qcfg.norm_dim)
            weight_dtype = weight.dtype
            weight_min = weight.amin(dim=norm_dim)
            weight_max = weight.amax(dim=norm_dim)
            # The subtraction can overflow in the source dtype even though the
            # endpoints are finite (for example -65504 and +65504 in FP16).
            span = weight_max.to(torch.float64) - weight_min.to(torch.float64)
            if not bool(torch.isfinite(span).all()):
                raise ValueError(
                    f"VPTQ: `{self.name}` normalization span is non-finite."
                )
            scale = span.clamp_min(_EPS)
            scale_target = scale.to(dtype=target_dtype)
            bias_target = weight_min.to(dtype=target_dtype)
            if not bool(torch.isfinite(scale_target).all()) or not bool(
                (scale_target > 0).all()
            ):
                raise ValueError(
                    f"VPTQ: `{self.name}` normalization scale cannot be represented "
                    f"as a finite positive {target_dtype} value."
                )
            if not bool(torch.isfinite(bias_target).all()):
                raise ValueError(
                    f"VPTQ: `{self.name}` normalization bias cannot be represented "
                    f"as a finite {target_dtype} value."
                )
            # Keep the source dtype when it can represent the validated values;
            # otherwise promote the stored affine fields to the target dtype.
            weight_scale = scale.to(dtype=weight_dtype)
            if not bool(torch.isfinite(weight_scale).all()) or not bool(
                (weight_scale > 0).all()
            ):
                weight_scale = scale_target
            weight_bias = weight_min.to(dtype=weight_dtype)
            if not bool(torch.isfinite(weight_bias).all()):
                weight_bias = bias_target

            compute_dtype = torch.promote_types(weight.dtype, target_dtype)
            weight_compute = weight.to(dtype=compute_dtype)
            if norm_dim == 1:
                # Different components of one vector use different stored
                # affine parameters. Normalize in that stored coordinate system.
                assignment_row_scale = scale_target.float()
                norm_scale = torch.where(
                    assignment_row_scale != 0, assignment_row_scale, 1.0
                )
                norm_bias = bias_target.float()
            else:
                norm_scale = scale.to(dtype=compute_dtype)
                norm_bias = weight_min.to(dtype=compute_dtype)
            weight = (
                weight_compute - norm_bias.unsqueeze(norm_dim)
            ) / norm_scale.unsqueeze(norm_dim)
            if norm_dim != 1:
                weight = weight.to(dtype=weight_dtype)

        perm = None
        if qcfg.enable_perm:
            perm = torch.argsort(torch.diagonal(hessian), descending=True, stable=True)
            weight = weight[:, perm]
            hessian = gather_symmetric_permutation(hessian, perm)

        # ``norm_dim=0`` divides each input channel by its own scale, so the
        # error in the original weight space is ``D * e`` with
        # ``D = diag(scale)``. Error feedback must minimize
        # ``e^T (D H D) e``; using the raw Hessian biases the compensation
        # toward channels whose normalization happened to be large.
        pass_hessian = hessian
        if qcfg.enable_norm and int(qcfg.norm_dim) == 0 and weight_scale is not None:
            channel_scale = weight_scale[perm] if perm is not None else weight_scale
            channel_scale = channel_scale.to(dtype=hessian.dtype, device=hessian.device)
            pass_hessian = hessian * channel_scale.unsqueeze(0) * channel_scale.unsqueeze(1)

        kmeans_weight = None
        if qcfg.kmeans_mode == "hessian":
            # Lloyd trains shared centroids in the normalized coordinates.
            # Its diagonal objective uses the same basis as error feedback.
            ordered_dead = dead if perm is None else dead[perm]
            importance = pass_hessian.diagonal().masked_fill(ordered_dead, 0.0)
            if qcfg.enable_norm and int(qcfg.norm_dim) == 0:
                importance = importance / importance.max().clamp_min(torch.finfo(importance.dtype).tiny)
            kmeans_weight = importance.to(weight.dtype).expand(rows, columns)

        group_bounds = [(0, outlier_size)] + [
            (
                outlier_size + index * group_size,
                min(columns, outlier_size + (index + 1) * group_size),
            )
            for index in range(group_num)
        ]

        centroids: Dict[int, Optional[torch.Tensor]] = {}
        working_centroids: Dict[int, Optional[torch.Tensor]] = {}
        for cidx, (start, end) in enumerate(group_bounds):
            vector_len = vector_lens[0] if cidx == 0 else vector_lens[1]
            num_centroids_for_group = num_centroids[0] if cidx == 0 else num_centroids[1]
            if num_centroids_for_group <= 1 or end <= start:
                centroids[cidx] = None
                working_centroids[cidx] = None
                continue

            vectors, _ = _matrix_to_vectors(weight[:, start:end], vector_len)
            group_weights = None
            if kmeans_weight is not None:
                weight_vectors, _ = _matrix_to_vectors(kmeans_weight[:, start:end], vector_len)
                group_weights = weight_vectors.mean(dim=1)
            kmeans_component_scale = None
            if assignment_row_scale is not None and vector_len > 0:
                kmeans_component_scale = _row_component_scales(
                    assignment_row_scale, vector_len, end - start
                )
            group_centroids, _ = _weighted_kmeans(
                vectors,
                num_centroids_for_group,
                group_weights,
                iters=qcfg.kmeans_iters,
                tol=qcfg.kmeans_tol,
                seed=qcfg.kmeans_seed,
                component_scale=kmeans_component_scale,
            )
            # Round-trip through the storage dtype so quantization math and
            # runtime dequantization see identical codebook values.
            centroids[cidx] = group_centroids.to(dtype=target_dtype)
            working_centroids[cidx] = centroids[cidx].to(dtype=torch.float32)
            if not bool(torch.isfinite(centroids[cidx]).all()) or not bool(
                torch.isfinite(working_centroids[cidx]).all()
            ):
                raise ValueError(
                    f"VPTQ: `{self.name}` codebook for group {cidx} cannot be "
                    f"represented as finite {target_dtype} values."
                )

        res_centroids: Dict[int, Optional[torch.Tensor]] = dict.fromkeys(centroids)
        working_res_centroids: Dict[int, Optional[torch.Tensor]] = dict.fromkeys(centroids)
        enable_residual = num_res_centroids[1] > 1

        # Both passes use the same damped inverse Hessian. Factorize it once:
        # the fp64 Cholesky is the dominant temporary for large layers, and the
        # residual pass previously recomputed it from identical inputs.
        inv_hessian = self._inverse_hessian_cholesky(pass_hessian).to(
            dtype=torch.float32
        )

        quantized, qerror, indices, res_indices = self._vptq_pass(
            weight=weight,
            inv_hessian=inv_hessian,
            group_bounds=group_bounds,
            vector_lens=vector_lens,
            centroids=working_centroids,
            res_centroids=None,
            enable_residual=False,
            assignment_row_scale=assignment_row_scale,
        )

        if enable_residual:
            for cidx, (start, end) in enumerate(group_bounds):
                vector_len = vector_lens[0] if cidx == 0 else vector_lens[1]
                num_res = num_res_centroids[0] if cidx == 0 else num_res_centroids[1]
                if num_res <= 1 or end <= start:
                    continue
                residual_vectors, _ = _matrix_to_vectors(qerror[:, start:end], vector_len)
                group_weights = None
                if kmeans_weight is not None:
                    weight_vectors, _ = _matrix_to_vectors(kmeans_weight[:, start:end], vector_len)
                    group_weights = weight_vectors.mean(dim=1)
                kmeans_component_scale = None
                if assignment_row_scale is not None and vector_len > 0:
                    kmeans_component_scale = _row_component_scales(
                        assignment_row_scale, vector_len, end - start
                    )
                group_res_centroids, _ = _weighted_kmeans(
                    residual_vectors,
                    num_res,
                    group_weights,
                    iters=qcfg.kmeans_iters,
                    tol=qcfg.kmeans_tol,
                    seed=qcfg.kmeans_seed,
                    component_scale=kmeans_component_scale,
                )
                res_centroids[cidx] = group_res_centroids.to(dtype=target_dtype)
                working_res_centroids[cidx] = res_centroids[cidx].to(dtype=torch.float32)
                if not bool(torch.isfinite(res_centroids[cidx]).all()) or not bool(
                    torch.isfinite(working_res_centroids[cidx]).all()
                ):
                    raise ValueError(
                        f"VPTQ: `{self.name}` residual codebook for group {cidx} "
                        f"cannot be represented as finite {target_dtype} values."
                    )

            quantized, qerror, indices, res_indices = self._vptq_pass(
                weight=weight,
                inv_hessian=inv_hessian,
                group_bounds=group_bounds,
                vector_lens=vector_lens,
                centroids=working_centroids,
                res_centroids=working_res_centroids,
                enable_residual=True,
                assignment_row_scale=assignment_row_scale,
            )

        if perm is not None:
            inverse_perm = torch.argsort(perm, stable=True)
            quantized = quantized[:, inverse_perm]
            hessian = hessian[inverse_perm][:, inverse_perm]

        if qcfg.enable_norm:
            norm_dim = int(qcfg.norm_dim)
            # Mirror the runtime kernel: codebooks and scales are stored in the
            # model dtype, but residual and affine arithmetic stay in FP32.
            scale = weight_scale.to(dtype=target_dtype).float()
            bias = weight_bias.to(dtype=target_dtype).float()
            quantized = (
                quantized.float() * scale.unsqueeze(norm_dim) + bias.unsqueeze(norm_dim)
            ).to(dtype=torch.float32)

        if not vptq_weight_is_finite(quantized):
            raise ValueError(
                f"VPTQ: `{self.name}` produced a non-finite quantized weight."
            )

        # Remove the solve-only placeholder before scoring calibration outputs.
        hessian.diagonal().masked_fill_(dead, 0.0)
        loss = self.hessian_weighted_error(
            weight_original=weight_original, quantized=quantized, hessian=hessian
        )
        if not math.isfinite(loss):
            raise ValueError(
                f"VPTQ: `{self.name}` produced a non-finite Hessian-weighted loss."
            )
        quantized = quantized.to(dtype=target_dtype)
        if not vptq_weight_is_finite(quantized):
            raise ValueError(
                f"VPTQ: `{self.name}` quantized weight cannot be represented as "
                f"finite {target_dtype} values."
            )

        result = VPTQQuantResult(
            centroids=centroids,
            indices=indices,
            res_centroids=res_centroids,
            res_indices=res_indices,
            weight_scale=weight_scale,
            weight_bias=weight_bias,
            perm=perm,
            outlier_size=outlier_size,
            group_size=group_size,
            group_num=group_num,
            index_bits=vptq_index_bits(num_centroids[1]),
            res_index_bits=vptq_index_bits(num_res_centroids[1]) if enable_residual else 0,
        )
        result.quantized_weight = quantized
        result.stats["fallback"] = self.fallback_used
        return result, loss

    def _inverse_hessian_cholesky(self, hessian: torch.Tensor) -> torch.Tensor:
        """Return `U` with `U^T U = (H + damp * mean(diag(H)) I)^-1`, `U` upper."""

        # Keep the damp on-device so per-module passes do not serialize on a
        # host scalar read. MPS has no float64 tensors, so it stays in float32;
        # every other backend keeps the float64 promotion it always used.
        diagonal_mean = torch.diagonal(hessian).mean()
        if hessian.device.type == "mps":
            damp = diagonal_mean * float(self.qcfg.percdamp)
        else:
            damp = diagonal_mean.to(torch.float64) * float(self.qcfg.percdamp)
        damped = hessian.clone()
        damped.diagonal().add_(damp.to(dtype=damped.dtype))

        try:
            from ..utils import mlx_linalg

            if mlx_linalg.metal_factor_supported(damped):
                return mlx_linalg.inverse_cholesky_factor(damped)
            cholesky = linalg_dispatch("cholesky", damped)
        except RuntimeError as exc:
            raise RuntimeError(
                f"VPTQ: Hessian for `{self.name}` is not positive definite; "
                "increase `percdamp` or provide more calibration data."
            ) from exc
        # The damped copy is only needed for the factorization. Release it
        # before the inversion so the peak stays at two `n x n` buffers.
        del damped

        # Invert and re-factor in place. `cholesky_inverse` allocates its own
        # output, so reusing the factor buffer avoids one more `n x n`
        # temporary; the alias is bitwise identical to the out-of-place call.
        linalg_dispatch("cholesky_inverse", cholesky, out=cholesky)
        return cholesky_upper(cholesky, out=cholesky)

    @torch.no_grad()
    def _vptq_pass(
        self,
        *,
        weight: torch.Tensor,
        inv_hessian: torch.Tensor,
        group_bounds,
        vector_lens,
        centroids: Dict[int, Optional[torch.Tensor]],
        res_centroids: Optional[Dict[int, Optional[torch.Tensor]]],
        enable_residual: bool,
        assignment_row_scale: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[int, Optional[torch.Tensor]], Dict[int, Optional[torch.Tensor]]]:
        """Sequential vector-quantization pass with Hessian error compensation."""

        device = weight.device
        rows, columns = weight.shape
        block_size = max(1, int(self.qcfg.block_size))
        row_metrics = {}
        if assignment_row_scale is not None:
            row_metrics = {
                length: _matrix_to_vectors(assignment_row_scale.unsqueeze(1), length)[0]
                for length in set(vector_lens)
                if length > 0
            }

        index_tensors: Dict[int, Optional[torch.Tensor]] = {}
        res_index_tensors: Dict[int, Optional[torch.Tensor]] = {}
        for cidx, (start, end) in enumerate(group_bounds):
            codebook = centroids.get(cidx)
            if codebook is None or end <= start:
                index_tensors[cidx] = None
                res_index_tensors[cidx] = None
                continue
            vector_len = vector_lens[0] if cidx == 0 else vector_lens[1]
            num_indices = math.ceil(rows / vector_len)
            index_tensors[cidx] = torch.zeros((num_indices, end - start), dtype=torch.int64, device=device)
            res_codebook = None if res_centroids is None else res_centroids.get(cidx)
            if enable_residual and res_codebook is not None:
                res_index_tensors[cidx] = torch.zeros_like(index_tensors[cidx])
            else:
                res_index_tensors[cidx] = None

        diag = torch.diagonal(inv_hessian)
        if bool((diag <= 0).any()):
            raise RuntimeError(f"VPTQ: non-positive inverse-Hessian diagonal for `{self.name}`.")
        # GPTQ Cholesky formulation: `U` is the upper Cholesky factor of
        # H^-1, so `U_kk^2 == (H^-1)_kk`; dividing the column error by `U_kk`
        # is the update rule used by the reference GPTQ implementation.
        inv_scale = 1.0 / diag

        weight = weight.clone().float()
        quantized = torch.zeros_like(weight)
        qerror = torch.zeros_like(weight)
        max_block_width = max(0, min(block_size, columns) - 1)
        rank_one_buffer = torch.empty(
            rows * max_block_width, dtype=weight.dtype, device=device
        )

        # A pass visits groups in order. Keep only the fixed operands of the
        # current main and residual codebooks, then release them at the boundary.
        screen_cache: _ScreenCache = {}
        screen_group = None
        for block_start in range(0, columns, block_size):
            block_end = min(block_start + block_size, columns)
            block_weight = weight[:, block_start:block_end].clone()
            block_qweight = torch.zeros_like(block_weight)
            block_error = torch.zeros_like(block_weight)
            block_inv = inv_hessian[block_start:block_end, block_start:block_end]

            for k in range(block_end - block_start):
                column_index = block_start + k
                column = block_weight[:, k : k + 1]
                cidx = vptq_group_for_column(
                    column_index, outlier_size=self._outlier_size, group_size=self._group_size
                )
                if cidx != screen_group:
                    screen_cache.clear()
                    screen_group = cidx
                q_column, index, res_index = self._quantize_column(
                    column,
                    column_index,
                    group_bounds=group_bounds,
                    vector_lens=vector_lens,
                    centroids=centroids,
                    res_centroids=res_centroids if enable_residual else None,
                    screen_cache=screen_cache,
                    row_metrics=row_metrics,
                )
                block_qweight[:, k : k + 1] = q_column

                if index is not None and index_tensors.get(cidx) is not None:
                    group_start = group_bounds[cidx][0]
                    index_tensors[cidx][:, column_index - group_start] = index
                if res_index is not None and res_index_tensors.get(cidx) is not None:
                    group_start = group_bounds[cidx][0]
                    res_index_tensors[cidx][:, column_index - group_start] = res_index

                error = (column - q_column) * inv_scale[column_index]
                if k + 1 < block_end - block_start:
                    _subtract_rank_one_update(
                        block_weight[:, k + 1 :],
                        error,
                        block_inv[k, k + 1 :],
                        rank_one_buffer,
                    )
                block_error[:, k : k + 1] = error

            quantized[:, block_start:block_end] = block_qweight
            qerror[:, block_start:block_end] = block_weight - block_qweight
            if block_end < columns:
                _propagate_block_error(
                    weight[:, block_end:],
                    block_error,
                    inv_hessian[block_start:block_end, block_end:],
                )

        return quantized, qerror, index_tensors, res_index_tensors

    def _quantize_column(
        self,
        column: torch.Tensor,
        column_index: int,
        *,
        group_bounds,
        vector_lens,
        centroids: Dict[int, Optional[torch.Tensor]],
        res_centroids: Optional[Dict[int, Optional[torch.Tensor]]],
        screen_cache: Optional[_ScreenCache] = None,
        row_metrics: Optional[Dict[int, torch.Tensor]] = None,
    ):
        del group_bounds
        cidx = vptq_group_for_column(
            column_index, outlier_size=self._outlier_size, group_size=self._group_size
        )
        codebook = centroids.get(cidx)
        if codebook is None:
            return column.clone(), None, None
        codebook = codebook.to(dtype=column.dtype)

        vector_len = vector_lens[0] if cidx == 0 else vector_lens[1]
        rows = column.shape[0]
        vectors, padded_rows = _matrix_to_vectors(column, vector_len)
        component_scale = None if row_metrics is None else row_metrics.get(vector_len)
        assignment, _ = _chunked_assign(
            vectors, codebook, screen_cache=screen_cache, component_scale=component_scale,
        )
        selected = codebook[assignment]

        res_assignment = None
        res_codebook = None if res_centroids is None else res_centroids.get(cidx)
        if res_codebook is not None:
            res_codebook = res_codebook.to(dtype=column.dtype)
            residual = vectors - selected
            res_assignment, _ = _chunked_assign(
                residual, res_codebook, screen_cache=screen_cache, component_scale=component_scale,
            )
            selected = selected + res_codebook[res_assignment]

        quantized_column = _vectors_to_matrix(selected, 1, padded_rows, rows)
        return quantized_column, assignment, res_assignment

    @staticmethod
    @torch.no_grad()
    def hessian_weighted_error(
        *,
        weight_original: torch.Tensor,
        quantized: torch.Tensor,
        hessian: torch.Tensor,
    ) -> float:
        """Normalized Hessian-weighted reconstruction error `E[e^T e H] / E[w^T w H]`."""

        delta = quantized.to(torch.float64) - weight_original.to(torch.float64)
        hessian = hessian.to(torch.float64)
        rows = delta.shape[0]
        chunk = max(1, int(_LOSS_CHUNK_BYTES // max(1, delta.shape[1] * 8)))

        error_sum = torch.zeros((), dtype=torch.float64, device=delta.device)
        weight_sum = torch.zeros((), dtype=torch.float64, device=delta.device)
        for start in range(0, rows, chunk):
            end = min(start + chunk, rows)
            error_block = delta[start:end] @ hessian
            weight_block = weight_original[start:end].to(torch.float64) @ hessian
            error_sum.add_((error_block * delta[start:end]).sum())
            weight_sum.add_((weight_block * weight_original[start:end].to(torch.float64)).sum())

        # Keep the reference energy as-is: an absolute floor turned total
        # signal loss on a small reference into a near-zero error (#5635).
        return relative_error_from_energies(
            float(error_sum.item()), float(weight_sum.abs().item())
        )
