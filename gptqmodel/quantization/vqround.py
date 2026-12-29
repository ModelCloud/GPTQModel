# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""VQRound vector-quantized adaptive rounding weight quantizer.

Clean-room implementation of the method described in "Revisiting Adaptive
Rounding with Vectorized Reparameterization for LLM Quantization"
(arXiv:2602.02151v1). A GPTQ-style Hessian-aware column sweep produces a base
integer part ``B`` and a fractional rounding residual ``R``; the latent
rounding matrix is reparameterized as vectors of length ``D`` and clustered
into a ``K``-entry codebook. The hardened rounding mask selects floor or ceil
for every weight and the result is packed with the ordinary GPTQ layout.

Only calibration-time math is implemented here. Model-wide knowledge
distillation training is a separate pipeline and is not part of this solver;
the hardened codes are directly packable as a GPTQ checkpoint.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from ..utils.fallback import should_use_fallback
from ..utils.logger import setup_logger
from ..utils.p2p import safe_move_to
from .config import FallbackStrategy, VQRoundConfig
from .gptq import GPTQ, native_correction_precision
from .quantizer import FitLimits


log = setup_logger()

#: Float elements per k-means assignment chunk (64 MiB in FP32). Keeping the
#: chunk fixed makes chunk accumulation deterministic and bounds device memory.
_KMEANS_CHUNK_ELEMENTS = 16 * 1024 * 1024

#: Float elements per elementwise work chunk (4 MiB in FP32). Keeping the
#: budget fixed bounds transient scratch while preserving per-element math.
_WORK_CHUNK_ELEMENTS = 1024 * 1024


@dataclass(frozen=True)
class VQRoundGrid:
    """One input-column group's affine grid."""

    start: int
    end: int
    scale: torch.Tensor
    zero: torch.Tensor
    maxq: int
    code_lo: Optional[torch.Tensor] = None
    code_hi: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class VQCodebookResult:
    """Reconstructed latent rounding matrix and its vector codebook."""

    alpha: torch.Tensor
    centers: torch.Tensor
    labels: torch.Tensor


@dataclass(frozen=True)
class VQRoundSolution:
    """Decoded weight reconstruction and its integer codes."""

    quantized: torch.Tensor
    codes: torch.Tensor


def _validate_sigmoid_bounds(gamma: float, zeta: float) -> None:
    if not (math.isfinite(gamma) and math.isfinite(zeta)):
        raise ValueError("VQRound: rounding sigmoid bounds must be finite.")
    if not (gamma < 0.0 and zeta > 1.0 and gamma < zeta):
        raise ValueError("VQRound: rounding sigmoid bounds require gamma < 0 and zeta > 1.")


def rectified_sigmoid(value: torch.Tensor, *, gamma: float = -0.1, zeta: float = 1.1) -> torch.Tensor:
    """Map latent rounding values through the clipped rectified sigmoid."""

    _validate_sigmoid_bounds(gamma, zeta)
    return torch.clamp(gamma + (zeta - gamma) * torch.sigmoid(value), 0.0, 1.0)


def inverse_rectified_sigmoid(value: torch.Tensor, *, gamma: float = -0.1, zeta: float = 1.1) -> torch.Tensor:
    """Invert the rectified sigmoid for residuals in ``[0, 1]``."""

    _validate_sigmoid_bounds(gamma, zeta)
    dtype = _work_dtype(value)
    out = torch.empty(value.shape, dtype=dtype, device=value.device)
    _inverse_rectified_sigmoid_into(value, out.view(-1), gamma=gamma, zeta=zeta)
    return out


def _inverse_rectified_sigmoid_into(
    value: torch.Tensor,
    out_flat: torch.Tensor,
    *,
    gamma: float,
    zeta: float,
    clamp: bool = False,
) -> None:
    """Fill a flat output with inverse rectified sigmoid values in chunks.

    Each element performs the same operations and dtype casts as the
    unchunked formula while bounding transient scratch.
    """

    # Form each logarithmic sum without narrowing the bounds before the
    # subtraction at the endpoints or overflowing the ratio between them.
    lower = out_flat.new_tensor(math.log(-gamma))
    upper = out_flat.new_tensor(math.log(zeta - 1.0))
    offset = 0
    for chunk in _iter_flat_chunks(value):
        work = chunk.to(dtype=out_flat.dtype, device=out_flat.device).clone()
        if clamp:
            work.clamp_(0.0, 1.0)
        # With symmetric bounds, zeta - 1 can differ from -gamma by an ulp.
        # Keep the exact half tie at zero without snapping adjacent residuals.
        tie_mask = work == 0.5 if zeta == 1.0 - gamma else None
        negated = work.neg()
        negated.log1p_()
        work.log_()
        alpha = torch.logaddexp(work, lower)
        alpha.sub_(torch.logaddexp(negated, upper))
        if tie_mask is not None:
            alpha.masked_fill_(tie_mask, 0.0)
        end = offset + alpha.numel()
        out_flat[offset:end] = alpha
        offset = end


def _row_tensor(
    value: Optional[torch.Tensor],
    *,
    rows: int,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
) -> Optional[torch.Tensor]:
    if value is None:
        return None
    tensor = value.to(device=device, dtype=dtype)
    if tensor.numel() == 1:
        return tensor.reshape(1).expand(rows)
    if tensor.numel() != rows:
        raise ValueError(f"VQRound: `{name}` has {tensor.numel()} entries, expected {rows}.")
    return tensor.reshape(rows)


def _work_dtype(*tensors: torch.Tensor) -> torch.dtype:
    if any(tensor.dtype is torch.float64 for tensor in tensors):
        return torch.float64
    return torch.float32


def _iter_flat_chunks(tensor: torch.Tensor):
    """Yield contiguous 1-D chunks of ``tensor`` bounded by the work budget."""

    def walk(value: torch.Tensor):
        if value.numel() == 0:
            return
        if value.is_contiguous():
            flat = value.view(-1)
            for start in range(0, flat.numel(), _WORK_CHUNK_ELEMENTS):
                yield flat[start : start + _WORK_CHUNK_ELEMENTS]
            return
        if value.dim() == 0:
            yield value.reshape(1)
            return
        if value.dim() == 1:
            for start in range(0, value.numel(), _WORK_CHUNK_ELEMENTS):
                yield value[start : start + _WORK_CHUNK_ELEMENTS].contiguous()
            return
        for index in range(value.shape[0]):
            yield from walk(value[index])

    yield from walk(tensor)


def _all_finite(tensor: torch.Tensor) -> bool:
    """Check finiteness in bounded chunks without a full-size mask."""

    for chunk in _iter_flat_chunks(tensor):
        if not bool(torch.isfinite(chunk).all()):
            return False
    return True


def _rect_chunks(rows: int, start: int, end: int):
    """Yield bounded ``(row0, row1, col0, col1)`` tiles for a grid column span."""

    if rows <= 0 or end <= start:
        return
    width = end - start
    col_step = min(width, _WORK_CHUNK_ELEMENTS)
    row_step = max(1, min(rows, _WORK_CHUNK_ELEMENTS // col_step))
    for col0 in range(start, end, col_step):
        col1 = min(col0 + col_step, end)
        for row0 in range(0, rows, row_step):
            yield row0, min(row0 + row_step, rows), col0, col1


def _validate_grids(
    grids: Sequence[VQRoundGrid],
    *,
    rows: int,
    columns: int,
) -> List[VQRoundGrid]:
    ordered = sorted(grids, key=lambda grid: grid.start)
    if not ordered:
        raise ValueError("VQRound: at least one quantization grid is required.")
    cursor = 0
    for grid in ordered:
        if grid.start != cursor or grid.end <= grid.start or grid.end > columns:
            raise ValueError("VQRound grids must cover every input column exactly once in order.")
        if not isinstance(grid.maxq, int) or isinstance(grid.maxq, bool) or grid.maxq < 0:
            raise ValueError(f"VQRound: invalid maxq {grid.maxq!r}.")
        for name, value in (("scale", grid.scale), ("zero", grid.zero)):
            if value.numel() not in (1, rows):
                raise ValueError(f"VQRound: grid `{name}` has {value.numel()} entries, expected {rows}.")
        for name, value in (("code_lo", grid.code_lo), ("code_hi", grid.code_hi)):
            if value is not None and value.numel() not in (1, rows):
                raise ValueError(f"VQRound: grid `{name}` has {value.numel()} entries, expected {rows}.")
        cursor = grid.end
    if cursor != columns:
        raise ValueError(f"VQRound grids cover {cursor} columns, expected {columns}.")
    return ordered


def _grid_bounds(
    grid: VQRoundGrid,
    *,
    rows: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    zeros = torch.zeros(rows, dtype=dtype, device=device)
    maxq = torch.full((rows,), float(grid.maxq), dtype=dtype, device=device)
    low = _row_tensor(grid.code_lo, rows=rows, device=device, dtype=dtype, name="code_lo")
    high = _row_tensor(grid.code_hi, rows=rows, device=device, dtype=dtype, name="code_hi")
    return (zeros if low is None else low), (maxq if high is None else high)


# ---------------------------------------------------------------------------
# Deterministic vector quantization (k-means)
# ---------------------------------------------------------------------------


def _chunk_size(length: int, width: int, chunk_elements: int) -> int:
    budget = max(1, int(chunk_elements))
    return max(1, min(length, budget // max(1, width)))


def _validate_kmeans_inputs(vectors: torch.Tensor, *, codebook_size: int, iters: int) -> Tuple[int, int]:
    if not torch.is_tensor(vectors):
        raise TypeError("VQRound: vectors must be a tensor.")
    if vectors.dim() != 2:
        raise ValueError(f"VQRound: vectors must be 2-D, got shape {tuple(vectors.shape)}.")
    length, dim = vectors.shape
    if length <= 0 or dim <= 0:
        raise ValueError(f"VQRound: vectors must be nonempty, got shape {tuple(vectors.shape)}.")
    if isinstance(codebook_size, bool) or not isinstance(codebook_size, int) or codebook_size < 1:
        raise ValueError(f"VQRound: codebook_size must be a positive integer, got {codebook_size!r}.")
    if isinstance(iters, bool) or not isinstance(iters, int) or iters < 1:
        raise ValueError(f"VQRound: kmeans iterations must be a positive integer, got {iters!r}.")
    if codebook_size > length:
        raise ValueError(
            f"VQRound: codebook_size ({codebook_size}) exceeds the number of "
            f"vectors ({length}); reduce `codebook_size` or decrease `vector_dim`."
        )
    if not _all_finite(vectors):
        raise ValueError("VQRound: vectors must contain only finite values.")
    return length, dim


@torch.no_grad()
def nearest_centroid_labels(
    vectors: torch.Tensor,
    centers: torch.Tensor,
    *,
    chunk_elements: Optional[int] = None,
) -> torch.Tensor:
    """Assign every vector to its nearest center.

    Equal distances always select the lowest center index on every device.
    """

    if not torch.is_tensor(vectors) or not torch.is_tensor(centers):
        raise TypeError("VQRound: vectors and centers must be tensors.")
    if vectors.dim() != 2 or centers.dim() != 2:
        raise ValueError("VQRound: vectors and centers must be 2-D.")
    length, dim = vectors.shape
    count, center_dim = centers.shape
    if dim != center_dim:
        raise ValueError(f"VQRound: vectors width {dim} does not match centers width {center_dim}.")
    if count <= 0 or length <= 0 or dim <= 0:
        raise ValueError("VQRound: vectors and centers must be nonempty.")
    dtype = _work_dtype(vectors, centers)
    device = vectors.device
    # Widen before subtraction so even opposite FP32 extremes and the
    # smallest FP32 differences have representable squared distances.
    distance_dtype = torch.float64 if device.type in {"cpu", "cuda"} else dtype
    work_centers = centers.to(dtype=distance_dtype, device=device)
    # Cast one vector component at a time so wide vectors do not shrink the tile.
    tile_width = count
    if vectors.dtype != distance_dtype:
        tile_width += 1
    if distance_dtype != dtype:
        tile_width *= 2
    chunk = _chunk_size(
        length,
        tile_width,
        _KMEANS_CHUNK_ELEMENTS if chunk_elements is None else chunk_elements,
    )
    labels = torch.empty(length, dtype=torch.long, device=device)
    for start in range(0, length, chunk):
        end = min(length, start + chunk)
        block = vectors[start:end]
        # Subtract the vectors before squaring. The norm/dot-product
        # expansion can round a nonzero distance down to zero near a center.
        distances = (block[:, :1].to(dtype=distance_dtype) - work_centers[:, 0]).square_()
        for component in range(1, dim):
            difference = block[:, component : component + 1].to(dtype=distance_dtype) - work_centers[:, component]
            distances.addcmul_(difference, difference)
            # Free the tile before allocating the next component's differences.
            del difference
        # argmin returns the first index for equal distances.
        labels[start:end] = distances.argmin(dim=1)
        del distances, block
    return labels


def _update_centroids(
    vectors: torch.Tensor,
    labels: torch.Tensor,
    centers: torch.Tensor,
    *,
    chunk_elements: int,
) -> torch.Tensor:
    length, dim = vectors.shape
    count = centers.shape[0]
    device = vectors.device
    dtype = vectors.dtype
    use_segments = device.type in {"cpu", "cuda"}
    sum_dtype = torch.float64 if use_segments else dtype
    sums = torch.zeros((count, dim), dtype=sum_dtype, device=device)
    counts = torch.zeros((count,), dtype=torch.long, device=device)
    if use_segments:
        # Budget the widened rows and the per-row sort metadata.
        chunk = _chunk_size(length, 2 * dim + 4, chunk_elements)
        boundaries = torch.arange(count + 1, device=device)
    else:
        chunk = _chunk_size(length, count, chunk_elements)
    for start in range(0, length, chunk):
        end = min(length, start + chunk)
        block = vectors[start:end]
        labels_block = labels[start:end]
        if use_segments:
            if count == 1:
                sums += block.sum(dim=0, keepdim=True, dtype=sum_dtype)
                counts += end - start
                continue
            sorted_labels, order = labels_block.sort(stable=True)
            offsets = torch.searchsorted(sorted_labels, boundaries)
            # Fixed row order avoids floating-point atomics. Keep totals wide
            # across chunks to retain the low bits before hardening.
            sums += torch.segment_reduce(block.index_select(0, order).to(sum_dtype), "sum", offsets=offsets)
            counts += offsets.diff()
        else:
            # Preserve the tensor-only fallback on other accelerator backends.
            one_hot = torch.nn.functional.one_hot(labels_block, count)
            sums += one_hot.to(dtype).transpose(0, 1) @ block
            counts += one_hot.sum(dim=0)
    populated = counts > 0
    safe_counts = torch.where(populated, counts, torch.ones_like(counts))
    updated = (sums / safe_counts.unsqueeze(1)).to(dtype)
    return torch.where(populated.unsqueeze(1), updated, centers)


def kmeans_centroids(
    vectors: torch.Tensor,
    *,
    codebook_size: int,
    iters: int,
    chunk_elements: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic k-means over ``vectors`` with evenly spaced seeding.

    Empty clusters retain their previous centroid. Ties in the nearest-center
    assignment resolve to the lowest index.
    """

    length, _dim = _validate_kmeans_inputs(vectors, codebook_size=codebook_size, iters=iters)
    dtype = _work_dtype(vectors)
    device = vectors.device
    work = vectors.to(dtype=dtype, device=device)
    if codebook_size == 1:
        seed_indices = torch.zeros(1, dtype=torch.long, device=device)
    else:
        steps = torch.arange(codebook_size, dtype=torch.long, device=device)
        seed_indices = steps * (length - 1) // (codebook_size - 1)
    centers = work.index_select(0, seed_indices).clone()
    budget = _KMEANS_CHUNK_ELEMENTS if chunk_elements is None else chunk_elements
    previous = None
    labels = torch.zeros(length, dtype=torch.long, device=device)
    converged = False
    for _ in range(iters):
        labels = nearest_centroid_labels(work, centers, chunk_elements=budget)
        if previous is not None and torch.equal(labels, previous):
            converged = True
            break
        previous = labels
        centers = _update_centroids(work, labels, centers, chunk_elements=budget)
    if not converged:
        # The last update moved the centroids after the assignment step, so
        # relabel against the final codebook to keep labels and centers
        # consistent for reconstruction.
        labels = nearest_centroid_labels(work, centers, chunk_elements=budget)
    return centers, labels


def vector_quantize_rounding(
    residual: torch.Tensor,
    *,
    vector_dim: int,
    codebook_size: int,
    kmeans_iters: int,
    gamma: float = -0.1,
    zeta: float = 1.1,
    chunk_elements: Optional[int] = None,
) -> VQCodebookResult:
    """Vector-quantize a fractional rounding matrix.

    The flattened matrix is padded with zeros to a multiple of ``vector_dim``,
    clustered, and restored to the input shape. Padding zeros are dropped.
    """

    return _vector_quantize_rounding(
        residual,
        vector_dim=vector_dim,
        codebook_size=codebook_size,
        kmeans_iters=kmeans_iters,
        gamma=gamma,
        zeta=zeta,
        chunk_elements=chunk_elements,
        reuse_input=False,
    )


def _vector_quantize_rounding(
    residual: torch.Tensor,
    *,
    vector_dim: int,
    codebook_size: int,
    kmeans_iters: int,
    gamma: float,
    zeta: float,
    chunk_elements: Optional[int],
    reuse_input: bool,
) -> VQCodebookResult:
    if not torch.is_tensor(residual):
        raise TypeError("VQRound: residual must be a tensor.")
    if residual.numel() == 0:
        raise ValueError("VQRound: residual must be nonempty.")
    if not _all_finite(residual):
        raise FloatingPointError("VQRound: residual must contain only finite values.")
    if isinstance(vector_dim, bool) or not isinstance(vector_dim, int) or vector_dim < 1:
        raise ValueError(f"VQRound: vector_dim must be a positive integer, got {vector_dim!r}.")
    _validate_sigmoid_bounds(gamma, zeta)
    numel = residual.numel()
    dtype = _work_dtype(residual)
    pad = (-numel) % vector_dim
    padded = numel + pad
    if reuse_input and pad == 0 and residual.is_contiguous() and residual.dtype is dtype:
        # The solver owns ``residual`` and no longer reads it after this call,
        # so the rounding plane can replace it in place.
        alpha_flat = residual.view(-1)
    else:
        alpha_flat = torch.empty(padded, dtype=dtype, device=residual.device)
        if pad:
            alpha_flat[numel:].zero_()
    _inverse_rectified_sigmoid_into(
        residual,
        alpha_flat[:numel],
        gamma=gamma,
        zeta=zeta,
        clamp=True,
    )
    vectors = alpha_flat.view(-1, vector_dim)
    centers, labels = kmeans_centroids(
        vectors,
        codebook_size=codebook_size,
        iters=kmeans_iters,
        chunk_elements=chunk_elements,
    )
    # Reconstruct in bounded label chunks directly into the output plane.
    vector_chunk = max(1, _WORK_CHUNK_ELEMENTS // vector_dim)
    for start in range(0, labels.numel(), vector_chunk):
        end = min(start + vector_chunk, labels.numel())
        element_start = start * vector_dim
        if element_start >= numel:
            break
        element_end = min(end * vector_dim, numel)
        gathered = centers.index_select(0, labels[start:end]).reshape(-1)
        alpha_flat[element_start:element_end] = gathered[: element_end - element_start]
    alpha = alpha_flat[:numel].reshape(residual.shape)
    return VQCodebookResult(alpha=alpha, centers=centers, labels=labels)


def harden_rounding(alpha: torch.Tensor) -> torch.Tensor:
    """Return the deterministic rounding mask; exact zero rounds up."""

    return (alpha >= 0).to(dtype=alpha.dtype)


# ---------------------------------------------------------------------------
# Residual initialization
# ---------------------------------------------------------------------------


def rtn_residual_init(weight: torch.Tensor, grids: Sequence[VQRoundGrid]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Plain floor/fraction residual initialization on the fitted grids."""

    if weight.dim() != 2:
        raise ValueError(f"VQRound: weight must be 2-D, got shape {tuple(weight.shape)}.")
    rows, columns = weight.shape
    ordered = _validate_grids(grids, rows=rows, columns=columns)
    dtype = _work_dtype(weight)
    device = weight.device
    base = torch.empty(weight.shape, dtype=dtype, device=device)
    residual = torch.empty(weight.shape, dtype=dtype, device=device)
    for grid in ordered:
        scale = _row_tensor(grid.scale, rows=rows, device=device, dtype=dtype, name="scale")
        for row0, row1, col0, col1 in _rect_chunks(rows, grid.start, grid.end):
            block = weight[row0:row1, col0:col1].to(dtype=dtype, device=device) / scale[row0:row1].unsqueeze(1)
            floored = torch.floor(block)
            base[row0:row1, col0:col1] = floored
            residual[row0:row1, col0:col1] = (block - floored).clamp(0.0, 1.0)
    return base, residual


def _column_grid_tensors(
    grids: Sequence[VQRoundGrid],
    *,
    rows: int,
    columns: int,
    device: torch.device,
    dtype: torch.dtype,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    by_column: List[Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = [None] * columns
    for grid in grids:
        scale = _row_tensor(grid.scale, rows=rows, device=device, dtype=dtype, name="scale")
        zero = _row_tensor(grid.zero, rows=rows, device=device, dtype=dtype, name="zero")
        low, high = _grid_bounds(grid, rows=rows, device=device, dtype=dtype)
        entry = (scale, zero, low, high)
        for column in range(grid.start, grid.end):
            by_column[column] = entry
    if any(entry is None for entry in by_column):
        raise ValueError("VQRound grids do not cover every column.")
    return [entry for entry in by_column if entry is not None]


def hessian_residual_init(
    weight: torch.Tensor,
    factor: torch.Tensor,
    grids: Sequence[VQRoundGrid],
    *,
    blocksize: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """GPTQ-style Hessian-aware residual initialization.

    ``factor`` is the upper Cholesky factor of the damped inverse Hessian,
    ``U^T U = (H + lambda I)^-1``. Every column snapshots ``w`` before the
    error-feedback update and stores ``B = floor(w / s)`` and
    ``R = clip(w / s - B - (w - q) / (U[j, j] * s), 0, 1)``.
    """

    if weight.dim() != 2:
        raise ValueError(f"VQRound: weight must be 2-D, got shape {tuple(weight.shape)}.")
    rows, columns = weight.shape
    if factor.dim() != 2 or factor.shape != (columns, columns):
        raise ValueError(f"VQRound: factor shape {tuple(factor.shape)} does not match {columns} input columns.")
    if isinstance(blocksize, bool) or not isinstance(blocksize, int) or blocksize < 1:
        raise ValueError(f"VQRound: blocksize must be a positive integer, got {blocksize!r}.")
    ordered = _validate_grids(grids, rows=rows, columns=columns)
    dtype = _work_dtype(weight, factor)
    device = weight.device
    work = torch.empty(weight.shape, dtype=dtype, device=device)
    work.copy_(weight)
    upper = factor.to(dtype=dtype, device=device)
    base = torch.empty_like(work)
    residual = torch.empty_like(work)
    column_grids = _column_grid_tensors(
        ordered,
        rows=rows,
        columns=columns,
        device=device,
        dtype=dtype,
    )
    for start in range(0, columns, blocksize):
        end = min(start + blocksize, columns)
        block = work[:, start:end].clone()
        errors = torch.zeros_like(block)
        for offset in range(end - start):
            column = start + offset
            scale, zero, low, high = column_grids[column]
            current = block[:, offset]
            quotient = current / scale
            floored = torch.floor(quotient)
            code = torch.clamp(torch.round(quotient) + zero, min=low, max=high)
            quantized = scale * (code - zero)
            diagonal = upper[column, column]
            error = (current - quantized) / diagonal
            residual_error = error / scale
            base[:, column] = floored
            residual[:, column] = torch.clamp(quotient - floored - residual_error, 0.0, 1.0)
            block[:, offset:] = block[:, offset:] - error.unsqueeze(1) * upper[column, column:end].unsqueeze(0)
            errors[:, offset] = error
        if end < columns:
            product = errors @ upper[start:end, end:]
            work[:, end:].sub_(product)
            del product
    return base, residual


# ---------------------------------------------------------------------------
# Hardening, code assembly and decoding
# ---------------------------------------------------------------------------


def assemble_codes(
    base_int: torch.Tensor,
    rounding: torch.Tensor,
    grids: Sequence[VQRoundGrid],
) -> torch.Tensor:
    """Assemble integer codes from base integers, rounding mask and zero points."""

    if base_int.dim() != 2 or rounding.shape != base_int.shape:
        raise ValueError("VQRound: base integers and rounding must share one 2-D shape.")
    rows, columns = base_int.shape
    ordered = _validate_grids(grids, rows=rows, columns=columns)
    dtype = _work_dtype(base_int, rounding)
    codes = torch.empty(base_int.shape, dtype=dtype, device=base_int.device)
    _assemble_codes_into(base_int, rounding, ordered, codes)
    return codes


def _assemble_codes_into(
    base_int: torch.Tensor,
    rounding: torch.Tensor,
    ordered: Sequence[VQRoundGrid],
    out: torch.Tensor,
) -> None:
    rows, _columns = base_int.shape
    dtype = _work_dtype(base_int, rounding)
    device = base_int.device
    for grid in ordered:
        zero = _row_tensor(grid.zero, rows=rows, device=device, dtype=dtype, name="zero")
        low, high = _grid_bounds(grid, rows=rows, device=device, dtype=dtype)
        for row0, row1, col0, col1 in _rect_chunks(rows, grid.start, grid.end):
            block = base_int[row0:row1, col0:col1].to(dtype=dtype, device=device)
            block = block + rounding[row0:row1, col0:col1].to(dtype=dtype, device=device)
            block = block + zero[row0:row1].unsqueeze(1)
            block = torch.clamp(
                block,
                min=low[row0:row1].unsqueeze(1),
                max=high[row0:row1].unsqueeze(1),
            )
            out[row0:row1, col0:col1] = block


def decode_codes(codes: torch.Tensor, grids: Sequence[VQRoundGrid]) -> torch.Tensor:
    """Decode integer codes on the per-row affine grids."""

    if codes.dim() != 2:
        raise ValueError(f"VQRound: codes must be 2-D, got shape {tuple(codes.shape)}.")
    rows, columns = codes.shape
    ordered = _validate_grids(grids, rows=rows, columns=columns)
    dtype = _work_dtype(codes)
    device = codes.device
    decoded = torch.empty(codes.shape, dtype=dtype, device=device)
    for grid in ordered:
        scale = _row_tensor(grid.scale, rows=rows, device=device, dtype=dtype, name="scale")
        zero = _row_tensor(grid.zero, rows=rows, device=device, dtype=dtype, name="zero")
        for row0, row1, col0, col1 in _rect_chunks(rows, grid.start, grid.end):
            block = codes[row0:row1, col0:col1].to(dtype=dtype, device=device)
            block = block - zero[row0:row1].unsqueeze(1)
            block = scale[row0:row1].unsqueeze(1) * block
            decoded[row0:row1, col0:col1] = block
    return decoded


def vqround_solve(
    weight: torch.Tensor,
    *,
    grids: Sequence[VQRoundGrid],
    factor: Optional[torch.Tensor] = None,
    block_size: int = 128,
    vector_dim: int = 8,
    codebook_size: int = 4096,
    kmeans_iters: int = 100,
    initialization: str = "gptq",
    gamma: float = -0.1,
    zeta: float = 1.1,
) -> VQRoundSolution:
    """Run residual initialization, VQ hardening and grid decoding."""

    if weight.dim() != 2:
        raise ValueError(f"VQRound: weight must be 2-D, got shape {tuple(weight.shape)}.")
    if initialization not in ("gptq", "rtn"):
        raise ValueError(f"VQRound: `initialization` must be 'gptq' or 'rtn', got {initialization!r}.")
    if initialization == "gptq" and factor is not None:
        base, residual = hessian_residual_init(weight, factor, grids, blocksize=block_size)
    else:
        base, residual = rtn_residual_init(weight, grids)
    encoded = _vector_quantize_rounding(
        residual,
        vector_dim=vector_dim,
        codebook_size=codebook_size,
        kmeans_iters=kmeans_iters,
        gamma=gamma,
        zeta=zeta,
        chunk_elements=None,
        reuse_input=True,
    )
    del residual
    rounding = encoded.alpha
    # ``encoded.alpha`` is owned by this solve, so hardening and code assembly
    # overwrite it and the base plane in place instead of allocating copies.
    rounding.ge_(0)
    del encoded
    rows, columns = base.shape
    ordered = _validate_grids(grids, rows=rows, columns=columns)
    _assemble_codes_into(base, rounding, ordered, base)
    del rounding
    codes = base
    quantized = decode_codes(codes, grids)
    return VQRoundSolution(quantized=quantized, codes=codes)


class VQRound(GPTQ):
    """GPTQ-family layer solver using vector-quantized adaptive rounding."""

    def __init__(self, module: nn.Module, qcfg: Optional[VQRoundConfig] = None, region_timer=None):
        if qcfg is None:
            qcfg = VQRoundConfig()
        if not isinstance(qcfg, VQRoundConfig):
            raise ValueError(
                "VQRound requires a VQRoundConfig; "
                f"got `{type(qcfg).__name__}`. Use `QuantizeConfig(method='vqround', ...)`."
            )
        super().__init__(module, qcfg=qcfg, region_timer=region_timer)

    def _group_ranges(self, columns: int) -> List[Tuple[int, int]]:
        group_size = self.qcfg.group_size
        if group_size is None or int(group_size) <= 0:
            return [(0, columns)]
        return [(start, min(start + int(group_size), columns)) for start in range(0, columns, int(group_size))]

    def _fit_grids(self, weight: torch.Tensor) -> List[VQRoundGrid]:
        columns = weight.shape[1]
        probe = copy.deepcopy(self.quantizer)
        if int(getattr(probe, "_maxq_value", 0)) <= 0:
            probe.configure(perchannel=True)
        limits = FitLimits.for_module(self.module)
        grids: List[VQRoundGrid] = []
        for start, end in self._group_ranges(columns):
            self._fit_weight_params(weight[:, start:end], probe, limits)
            grids.append(
                VQRoundGrid(
                    start=start,
                    end=end,
                    scale=probe.scale.detach().reshape(-1).clone(),
                    zero=probe.zero.detach().reshape(-1).clone(),
                    maxq=int(probe._maxq_value),
                    code_lo=(None if probe.code_lo is None else probe.code_lo.detach().reshape(-1).clone()),
                    code_hi=(None if probe.code_hi is None else probe.code_hi.detach().reshape(-1).clone()),
                )
            )
        return grids

    @torch.inference_mode()
    def _quantize_impl(self, blocksize: int = 128):
        if isinstance(self.module, nn.Embedding):
            return super()._quantize_impl(blocksize=blocksize)

        if self.nsamples == 0 or should_use_fallback(self.fallback, float(self.nsamples), self.expected_nsamples):
            return super()._quantize_impl(blocksize=blocksize)

        start_time = time.time()
        target_device = getattr(self.module, "target_device", None)
        result_device = torch.device(self.module.weight.data.device)
        self.finalize_hessian(target_device=target_device)
        self._release_deferred_hessian_sources()
        if self.H is None:
            raise RuntimeError(f"VQRound: module `{self.name}` has no captured Hessian.")

        module_copy = self.module_copy
        self.module_copy = None
        valid_columns = self._original_columns if self._tp_pad_cols else self.columns
        original_diagonal = self.H.diagonal()[:valid_columns].clone()
        dead_columns = original_diagonal == 0

        def solve():
            hessian = self.H if valid_columns == self.columns else self.H[:valid_columns, :valid_columns]
            weight = (
                self.clone_module(device=hessian.device)
                if module_copy is None
                else safe_move_to(module_copy, hessian.device)
            )
            if valid_columns != self.columns:
                # Tensor-parallel padding is not a real weight column. Keep it
                # out of the grid fit, residual sweep and vector clustering so
                # dummy columns cannot perturb the quantized payload.
                weight = weight[:, :valid_columns]
            diagonal = original_diagonal.to(device=hessian.device)
            dead = dead_columns.to(device=hessian.device)
            permutation = None
            if self.qcfg.desc_act:
                # Deterministic ordering contract: activation ordering is a
                # permutation decision, so equal diagonal entries keep their
                # original column order on every device.
                permutation = torch.argsort(diagonal, descending=True, stable=True)
                weight = weight[:, permutation]
                hessian = hessian[permutation[:, None], permutation]
                diagonal = diagonal[permutation]
                dead = dead[permutation]

            with native_correction_precision(hessian.device):
                weight.masked_fill_(dead.unsqueeze(0), 0.0)
                grids = self._fit_grids(weight)
                factor = None
                damping = 0.0
                if self.qcfg.initialization == "gptq":
                    live_count = (~dead).sum()
                    live_mean = diagonal.sum() / live_count.clamp_min(1)
                    placeholder = torch.where(live_count > 0, live_mean, torch.ones_like(live_mean))
                    factor_diagonal = hessian.diagonal()
                    factor_diagonal.masked_fill_(dead, placeholder)
                    try:
                        factor, used_damping = self.hessian_inverse(hessian)
                    finally:
                        # Factorization can floor the diagonal during recovery.
                        # Restore the observed Gram for scoring and any retry.
                        factor_diagonal.copy_(diagonal)
                    if factor is not None:
                        factor = factor.to(dtype=torch.float32)
                        damping = used_damping
                    else:
                        log.warn(
                            "VQRound: module `%s` Hessian factorization failed; using plain residual initialization.",
                            self.name,
                        )
                quantized = vqround_solve(
                    weight,
                    grids=grids,
                    factor=factor,
                    block_size=blocksize,
                    vector_dim=self.qcfg.vector_dim,
                    codebook_size=self.qcfg.codebook_size,
                    kmeans_iters=self.qcfg.kmeans_iters,
                    initialization=self.qcfg.initialization,
                    gamma=self.qcfg.rounding_gamma,
                    zeta=self.qcfg.rounding_zeta,
                ).quantized
                del factor
                delta = weight - quantized
                del weight
                product = delta @ hessian
                delta.mul_(product)
                del product
                loss = 0.5 * delta.sum()
                del delta
            avg_loss = float(loss.item())
            if not math.isfinite(avg_loss) or not _all_finite(quantized):
                return None
            return quantized, grids, permutation, damping, avg_loss

        def prepare_cpu(device):
            self.H = safe_move_to(self.H, device)

        try:
            try:
                result, _ = self._run_with_accelerator_oom_cpu_fallback(
                    solve,
                    source_device=self.H.device,
                    stage="VQRound solve",
                    prepare_cpu=prepare_cpu,
                )
            except FloatingPointError:
                result = None
            if result is None:
                log.warn(
                    "VQRound: module `%s` -> non-finite reconstruction; using GPTQ RTN fallback.",
                    self.name,
                )
                self.H = None
                result = self._fallback_quantize(FallbackStrategy.RTN, blocksize)
                if not _all_finite(result[0]):
                    self.release_replay_pack()
                    raise ValueError(f"VQRound: module `{self.name}` produced non-finite RTN weights.")
                return result

            quantized, grids, permutation, damping, avg_loss = result
            del result
            if permutation is not None:
                inverse = torch.argsort(permutation, stable=True)
                quantized = quantized[:, inverse]

            valid_columns = self._original_columns if self._tp_pad_cols else self.columns
            group_size = (
                valid_columns
                if self.qcfg.group_size is None or int(self.qcfg.group_size) <= 0
                else int(self.qcfg.group_size)
            )
            g_idx = torch.arange(valid_columns, dtype=torch.int32, device=quantized.device) // group_size
            if permutation is not None:
                g_idx = g_idx[inverse]

            if self._tp_pad_cols:
                valid_columns = self._original_columns
                quantized = quantized[:, :valid_columns]
                g_idx = g_idx[:valid_columns]

            scale = torch.stack([grid.scale for grid in grids], dim=1)
            zero = torch.stack([grid.zero for grid in grids], dim=1)
            if self._tp_pad_cols:
                valid_columns = self._original_columns
                scale = self.truncate_last_dim(scale, valid_columns)
                zero = self.truncate_last_dim(zero, valid_columns)

            quantized = self._narrow_reconstruction(quantized)
            scale, zero = self._sanitize_scale_and_log(scale, zero)
            quantized = safe_move_to(quantized, result_device)

            duration = time.time() - start_time
            return (
                quantized,
                scale,
                zero,
                g_idx,
                duration,
                avg_loss,
                damping,
                self.nsamples,
            )
        finally:
            self.H = None


__all__ = [
    "VQRound",
    "VQRoundGrid",
    "VQCodebookResult",
    "VQRoundSolution",
    "rectified_sigmoid",
    "inverse_rectified_sigmoid",
    "nearest_centroid_labels",
    "kmeans_centroids",
    "vector_quantize_rounding",
    "harden_rounding",
    "rtn_residual_init",
    "hessian_residual_init",
    "assemble_codes",
    "decode_codes",
    "vqround_solve",
]
