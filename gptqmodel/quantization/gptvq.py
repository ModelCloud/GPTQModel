# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room GPTVQ vector-quantization codec solver and layer task.

The solver follows the GPTVQ paper's Hessian-weighted k-means codebook fit
and the GPTQ-style sequential error compensation along the upper Cholesky
factor of the damped inverse Hessian.  The stored payload uses
``gptvq_codec`` (layout ``gptvq-d2-v1``).
"""

from __future__ import annotations

import contextlib
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from gptqmodel_torch.conv1d import Conv1D
from gptqmodel_torch.linalg._gpu_dispatch import try_gpu

from ..looper.named_module import NamedModule
from ..utils.fallback import should_use_fallback
from ..utils.logger import setup_logger
from ..utils.p2p import safe_move_to
from .device_order import device_reduction_key as _device_reduction_key
from .gptq import recover_damped_hessian_factor
from .gptvq_codec import (
    GPTVQ_CODEBOOK_SIZE,
    GPTVQ_GROUP_COLUMNS,
    GPTVQ_GROUP_ROWS,
    GPTVQ_GROUP_SIZE,
    GPTVQ_INDEX_BITS,
    GPTVQ_LAYOUT_VERSION,
    GPTVQ_VECTOR_SIZE,
    decode_gptvq_codebook,
    decode_gptvq_weight,
    gptvq_group_bytes,
    gptvq_payload_bytes,
    gptvq_stored_bpw,
    pack_gptvq_indices,
    quantize_gptvq_codebook,
    validate_gptvq_dims,
)
from .quantizer import _neutralize_dead_columns


log = setup_logger()

_COVARIANCE_RIDGES = (1e-6, 1e-4, 1e-2, 1.0)
_LOSS_CHUNK_ELEMENTS = 2 << 20
_SELECT_DIRECT_ELEMENTS = 1 << 18
_DISTANCE_WEIGHT_CHUNK_ELEMENTS = 2 << 20


def _work_copy(tensor: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Return a private work-dtype copy with at most one allocation."""

    detached = tensor.detach()
    if detached.device == device and detached.dtype == dtype:
        return detached.clone()
    return detached.to(device=device, dtype=dtype)


def _gptvq_loss(
    weight: torch.Tensor,
    decoded: torch.Tensor,
    hessian: torch.Tensor,
    *,
    chunk_elements: int = _LOSS_CHUNK_ELEMENTS,
) -> float:
    """Return ``0.5 * sum((W - D) * ((W - D) @ H.T))`` in bounded FP64 chunks."""

    rows, columns = weight.shape
    if chunk_elements <= 0:
        raise ValueError("GPTVQ loss chunk_elements must be positive.")
    row_chunk = max(1, min(rows, chunk_elements // max(1, columns)))
    column_chunk = max(1, min(columns, chunk_elements // max(1, columns)))
    total = torch.zeros((), dtype=torch.float64, device=weight.device)
    for row_start in range(0, rows, row_chunk):
        row_stop = min(row_start + row_chunk, rows)
        residual = weight[row_start:row_stop].to(torch.float64)
        residual.sub_(decoded[row_start:row_stop])
        row_total = torch.zeros((), dtype=torch.float64, device=weight.device)
        for column_start in range(0, columns, column_chunk):
            column_stop = min(column_start + column_chunk, columns)
            # Column block of H.T is the transposed row block of H.
            hessian_block = (
                hessian[column_start:column_stop].transpose(0, 1).to(torch.float64)
            )
            product = residual @ hessian_block
            product.mul_(residual[:, column_start:column_stop])
            row_total.add_(product.sum())
        total.add_(row_total)
    return float((0.5 * total).item())


@dataclass
class GPTVQQuantResult:
    """Packed GPTVQ payload and its decoded reconstruction."""

    indices: torch.Tensor
    codebook: torch.Tensor
    codebook_scale: torch.Tensor
    quantized_weight: Optional[torch.Tensor]
    in_features: int
    out_features: int
    bits: int
    group_size: int
    group_rows: int
    group_columns: int
    vector_size: int
    index_bits: int
    layout_version: str
    stats: Dict[str, Any] = field(default_factory=dict)


def gptvq_distance_weights(u_factor: torch.Tensor) -> torch.Tensor:
    """Return column weights ``1 / diag(U^T U)`` for an upper factor ``U``."""

    if not isinstance(u_factor, torch.Tensor):
        raise ValueError("GPTVQ distance weights require a torch.Tensor factor.")
    if u_factor.ndim != 2 or u_factor.shape[0] != u_factor.shape[1]:
        raise ValueError(
            "GPTVQ distance factor must be a square 2-D tensor, got shape "
            f"{tuple(u_factor.shape)}."
        )
    if u_factor.shape[0] <= 0:
        raise ValueError("GPTVQ distance factor must be non-empty.")
    if not u_factor.is_floating_point():
        raise ValueError(
            f"GPTVQ distance factor must be floating point, got {u_factor.dtype}."
        )
    if not bool(torch.isfinite(u_factor).all()):
        raise ValueError("GPTVQ distance factor contains non-finite values.")
    columns = u_factor.shape[1]
    p_diag = torch.empty(
        (columns,), dtype=u_factor.dtype, device=u_factor.device
    )
    column_chunk = max(
        1, _DISTANCE_WEIGHT_CHUNK_ELEMENTS // max(1, u_factor.shape[0])
    )
    for start in range(0, columns, column_chunk):
        stop = min(start + column_chunk, columns)
        block = u_factor[:, start:stop]
        p_diag[start:stop] = (block * block).sum(dim=0)
    if not bool(torch.isfinite(p_diag).all()):
        raise ValueError("GPTVQ inverse-Hessian diagonal is non-finite.")
    if bool((p_diag <= 0).any()):
        raise ValueError("GPTVQ inverse-Hessian diagonal must be strictly positive.")
    return 1.0 / p_diag


def select_gptvq_indices(
    vectors: torch.Tensor,
    centroids: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return weighted nearest-centroid indices and distances.

    Shapes are ``vectors[..., N, d]``, ``centroids[..., K, d]`` and
    ``weights[..., N, d]`` (broadcastable).  Exact ties pick the lowest index.
    """

    if not isinstance(vectors, torch.Tensor) or not isinstance(
        centroids, torch.Tensor
    ):
        raise ValueError("GPTVQ selection requires tensor vectors and centroids.")
    if not isinstance(weights, torch.Tensor):
        raise ValueError("GPTVQ selection requires a tensor of weights.")
    if vectors.ndim < 2 or centroids.ndim < 2:
        raise ValueError("GPTVQ selection tensors must have at least 2 dimensions.")
    if vectors.shape[-1] != centroids.shape[-1]:
        raise ValueError(
            "GPTVQ selection vector and centroid dimensions must match, got "
            f"{vectors.shape[-1]} and {centroids.shape[-1]}."
        )
    if weights.ndim < 1 or weights.shape[-1] != vectors.shape[-1]:
        raise ValueError(
            "GPTVQ selection weight last dimension must match the vector dimension."
        )
    dims = int(vectors.shape[-1])
    centroids_count = int(centroids.shape[-2])
    try:
        diff_shape = torch.broadcast_shapes(
            vectors.unsqueeze(-2).shape,
            centroids.unsqueeze(-3).shape,
            weights.unsqueeze(-2).shape,
        )
        direct = math.prod(diff_shape) <= _SELECT_DIRECT_ELEMENTS
        if direct:
            diff = vectors.unsqueeze(-2) - centroids.unsqueeze(-3)
            distances = (diff * diff * weights.unsqueeze(-2)).sum(dim=-1)
        else:
            # Accumulate one coordinate at a time so the [..., N, K, d]
            # weighted difference never materializes.
            delta = (
                vectors[..., 0].unsqueeze(-1) - centroids[..., 0].unsqueeze(-2)
            )
            distances = (delta * delta) * weights[..., 0].unsqueeze(-1)
            for dim in range(1, dims):
                delta = (
                    vectors[..., dim].unsqueeze(-1)
                    - centroids[..., dim].unsqueeze(-2)
                )
                distances.add_(
                    (delta * delta) * weights[..., dim].unsqueeze(-1)
                )
    except RuntimeError as exc:
        raise ValueError(f"GPTVQ selection shapes are not broadcastable: {exc}") from exc
    min_value = distances.amin(dim=-1)
    matches = distances == min_value.unsqueeze(-1)
    if direct:
        positions_dtype = torch.int64
    else:
        positions_dtype = (
            torch.int32
            if centroids_count <= torch.iinfo(torch.int32).max - 1
            else torch.int64
        )
    positions = torch.arange(
        centroids_count, device=distances.device, dtype=positions_dtype
    )
    shape = [1] * distances.ndim
    shape[-1] = centroids_count
    positions = positions.view(shape).expand_as(distances)
    big = torch.iinfo(positions_dtype).max
    candidate = torch.where(matches, positions, big)
    indices = candidate.amin(dim=-1)
    if indices.dtype != torch.int64:
        indices = indices.to(torch.int64)
    return indices, min_value


def _covariance_inv_ex(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if matrix.device.type != "cuda":
        return torch.linalg.inv_ex(matrix)
    result = try_gpu("inv_ex", matrix)
    if result is not None:
        return result
    # Keep the small covariance fallback off the unqualified concurrent GPU path.
    inverse, info = torch.linalg.inv_ex(matrix.cpu())
    return inverse.to(matrix.device), info.to(matrix.device)


def _invert_covariance(sigma: torch.Tensor) -> torch.Tensor:
    """Invert batched covariance matrices with a deterministic ridge fallback."""

    batches, dims, _ = sigma.shape
    eye = torch.eye(dims, dtype=sigma.dtype, device=sigma.device)
    try:
        inverse, info = _covariance_inv_ex(sigma)
    except RuntimeError:
        inverse = torch.zeros_like(sigma)
        info = torch.ones(batches, dtype=torch.int32, device=sigma.device)
    bad = (info != 0) | (~torch.isfinite(inverse).all(dim=(-2, -1)))
    if not bool(bad.any()):
        return inverse
    for batch_index in range(batches):
        if not bool(bad[batch_index]):
            continue
        matrix = sigma[batch_index]
        diag_mean = torch.diagonal(matrix).mean()
        if bool(torch.isfinite(diag_mean)) and float(diag_mean.item()) > 0.0:
            scale = float(diag_mean.item())
        else:
            scale = 0.0
        recovered = None
        for ridge in _COVARIANCE_RIDGES:
            candidate = matrix + eye * (float(ridge) * scale)
            try:
                candidate_inverse, candidate_info = _covariance_inv_ex(candidate)
            except RuntimeError:
                continue
            if int(candidate_info.item()) == 0 and bool(
                torch.isfinite(candidate_inverse).all()
            ):
                recovered = candidate_inverse
                break
        if recovered is None:
            recovered = eye
        inverse[batch_index] = recovered
    return inverse


def mahalanobis_initialize(
    vectors: torch.Tensor,
    n_centroids: int = GPTVQ_CODEBOOK_SIZE,
) -> torch.Tensor:
    """Initialize centroids at evenly spaced ranks of Mahalanobis distance."""

    if not isinstance(vectors, torch.Tensor):
        raise ValueError("GPTVQ Mahalanobis initialization requires a tensor.")
    if vectors.ndim < 2:
        raise ValueError(
            "GPTVQ Mahalanobis initialization requires [..., N, d] vectors."
        )
    if not vectors.is_floating_point():
        raise ValueError(
            f"GPTVQ Mahalanobis initialization requires floating vectors, got {vectors.dtype}."
        )
    if isinstance(n_centroids, bool) or not isinstance(n_centroids, int) or n_centroids <= 0:
        raise ValueError(
            f"GPTVQ n_centroids must be a positive integer, got {n_centroids!r}."
        )
    if not bool(torch.isfinite(vectors).all()):
        raise ValueError("GPTVQ Mahalanobis initialization input is non-finite.")
    count, dims = vectors.shape[-2:]
    if count <= 0 or dims <= 0:
        raise ValueError("GPTVQ Mahalanobis initialization requires non-empty vectors.")
    work_dtype = torch.float64 if vectors.dtype == torch.float64 else torch.float32
    work = vectors.to(work_dtype)
    leading = work.shape[:-2]
    flat = work.reshape(-1, count, dims)
    batches = flat.shape[0]
    centered = flat - flat.mean(dim=1, keepdim=True)
    sigma = torch.matmul(centered.transpose(1, 2), centered) / float(count)
    inverse = _invert_covariance(sigma)
    projected = torch.matmul(centered, inverse)
    distances = (projected * centered).sum(dim=-1)
    order = torch.argsort(distances, dim=1, stable=True)
    ranks = torch.round(
        torch.linspace(0, count - 1, n_centroids, dtype=torch.float64, device=work.device)
    ).to(torch.int64)
    positions = order.gather(1, ranks.unsqueeze(0).expand(batches, n_centroids))
    selected = flat.gather(
        1, positions.unsqueeze(-1).expand(-1, -1, dims)
    )
    return selected.reshape(*leading, n_centroids, dims)


def gptvq_weighted_mean_update(
    vectors: torch.Tensor,
    assignments: torch.Tensor,
    weights: torch.Tensor,
    *,
    n_centroids: int = GPTVQ_CODEBOOK_SIZE,
) -> torch.Tensor:
    """Weighted M-step for GPTVQ codebooks; empty clusters become zero."""

    if not isinstance(vectors, torch.Tensor) or vectors.ndim < 2:
        raise ValueError("GPTVQ M-step vectors must have shape [..., N, d].")
    if not vectors.is_floating_point():
        raise ValueError(
            f"GPTVQ M-step vectors must be floating point, got {vectors.dtype}."
        )
    if not isinstance(assignments, torch.Tensor):
        raise ValueError("GPTVQ M-step assignments must be a tensor.")
    if assignments.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise ValueError(
            f"GPTVQ M-step assignments must be integer, got {assignments.dtype}."
        )
    if tuple(assignments.shape) != tuple(vectors.shape[:-1]):
        raise ValueError(
            "GPTVQ M-step assignments must match the vector batch and count, got "
            f"{tuple(assignments.shape)} for {tuple(vectors.shape[:-1])}."
        )
    if isinstance(n_centroids, bool) or not isinstance(n_centroids, int) or n_centroids <= 0:
        raise ValueError(
            f"GPTVQ n_centroids must be a positive integer, got {n_centroids!r}."
        )
    # An exclusive bound of 256 wraps to zero in a uint8 comparison.
    # Skip the upper test when every representable value fits the codebook.
    if bool((assignments < 0).any()) or (
        n_centroids <= torch.iinfo(assignments.dtype).max and bool((assignments >= n_centroids).any())
    ):
        raise ValueError("GPTVQ M-step assignments are out of range.")
    if not isinstance(weights, torch.Tensor):
        raise ValueError("GPTVQ M-step weights must be a tensor.")
    if weights.shape[-2:] != vectors.shape[-2:]:
        raise ValueError(
            "GPTVQ M-step weights must match the vector shape, got "
            f"{tuple(weights.shape)} for {tuple(vectors.shape)}."
        )
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("GPTVQ M-step weights contain non-finite values.")
    try:
        weights_b = torch.broadcast_to(weights, vectors.shape)
    except RuntimeError as exc:
        raise ValueError(
            f"GPTVQ M-step weights are not broadcastable: {exc}"
        ) from exc
    work_dtype = torch.promote_types(vectors.dtype, weights.dtype)
    vector_work = vectors.to(work_dtype)
    weights_work = weights_b.to(work_dtype)
    weighted_vectors = vector_work * weights_work
    # Build the boolean assignment mask directly instead of an int64 one-hot
    # plane; the promoted values are identical.
    centroids = torch.arange(n_centroids, device=assignments.device)
    one_hot = (
        assignments.unsqueeze(-1) == centroids
    ).to(work_dtype)
    numerator = torch.einsum("...nk,...nd->...kd", one_hot, weighted_vectors)
    denominator = torch.einsum("...nk,...nd->...kd", one_hot, weights_work)
    # The diagonal pseudoinverse maps unobserved coordinates to zero.
    # Every positive weight sum must retain its scale in the weighted mean.
    return numerator / torch.where(denominator == 0, 1.0, denominator)


def gptvq_apply_compensation(
    work: torch.Tensor,
    u_factor: torch.Tensor,
    errors: torch.Tensor,
    source_start: int,
    source_stop: int,
    target_start: int,
    target_stop: int,
) -> torch.Tensor:
    """Subtract normalized errors over ``source`` columns from ``target`` columns.

    ``errors`` has shape ``[rows, source_stop - source_start]`` and is already
    divided by ``diag(U)``.  The update is ``errors @ U[source, target]``.
    """

    if not isinstance(work, torch.Tensor) or work.ndim != 2:
        raise ValueError("GPTVQ compensation work must be a 2-D tensor.")
    if not isinstance(u_factor, torch.Tensor) or u_factor.ndim != 2:
        raise ValueError("GPTVQ compensation factor must be a 2-D tensor.")
    if not isinstance(errors, torch.Tensor) or errors.ndim != 2:
        raise ValueError("GPTVQ compensation errors must be a 2-D tensor.")
    rows, columns = work.shape
    if u_factor.shape != (columns, columns):
        raise ValueError(
            f"GPTVQ compensation factor must have shape {(columns, columns)}, "
            f"got {tuple(u_factor.shape)}."
        )
    for value, name in (
        (source_start, "source_start"),
        (source_stop, "source_stop"),
        (target_start, "target_start"),
        (target_stop, "target_stop"),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"GPTVQ compensation {name} must be an integer.")
    if not (0 <= source_start <= source_stop <= columns):
        raise ValueError(
            "GPTVQ compensation source columns must satisfy "
            "0 <= source_start <= source_stop <= columns."
        )
    if not (0 <= target_start <= target_stop <= columns):
        raise ValueError(
            "GPTVQ compensation target columns must satisfy "
            "0 <= target_start <= target_stop <= columns."
        )
    if tuple(errors.shape) != (rows, source_stop - source_start):
        raise ValueError(
            "GPTVQ compensation errors must have shape "
            f"{(rows, source_stop - source_start)}, got {tuple(errors.shape)}."
        )
    if target_start >= target_stop:
        return work
    work[:, target_start:target_stop] -= (
        errors @ u_factor[source_start:source_stop, target_start:target_stop]
    )
    return work


def _validate_solver_scalar(value, name: str, *, allow_zero: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"GPTVQ {name} must be a finite number, got {value!r}.")
    number = float(value)
    if not math.isfinite(number) or number < 0.0 or (not allow_zero and number == 0.0):
        raise ValueError(f"GPTVQ {name} must be a finite non-negative number, got {value!r}.")
    return number


def solve_gptvq_weight(
    weight: torch.Tensor,
    hessian: torch.Tensor,
    *,
    damp_percent: float = 0.01,
    damp_auto_increment: float = 0.0,
    group_rows: int = GPTVQ_GROUP_ROWS,
    group_columns: int = GPTVQ_GROUP_COLUMNS,
    vector_size: int = GPTVQ_VECTOR_SIZE,
    index_bits: int = GPTVQ_INDEX_BITS,
    kmeans_iters: int = 100,
    block_size: int = 128,
    work_dtype: Optional[torch.dtype] = None,
    name: str = "",
    module_name: str = "",
    owns_hessian: bool = False,
) -> GPTVQQuantResult:
    """Quantize one ``[out, in]`` weight matrix against a calibration Hessian.

    When ``owns_hessian`` is true and the Hessian already matches the work
    device and dtype, the solver may neutralize dead columns in place instead
    of copying the full matrix; the caller must not reuse that tensor.
    """

    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError("GPTVQ weight must be a 2-D torch.Tensor.")
    if not weight.is_floating_point():
        raise ValueError(
            f"GPTVQ weight must be floating point, got {weight.dtype}."
        )
    if not isinstance(hessian, torch.Tensor) or hessian.ndim != 2:
        raise ValueError("GPTVQ hessian must be a 2-D torch.Tensor.")
    if not hessian.is_floating_point():
        raise ValueError(
            f"GPTVQ hessian must be floating point, got {hessian.dtype}."
        )
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    if out_features <= 0 or in_features <= 0:
        raise ValueError("GPTVQ weight dimensions must be positive.")
    if tuple(hessian.shape) != (in_features, in_features):
        raise ValueError(
            f"GPTVQ hessian must have shape {(in_features, in_features)}, "
            f"got {tuple(hessian.shape)}."
        )
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("GPTVQ weight contains non-finite values.")
    if not bool(torch.isfinite(hessian).all()):
        raise ValueError("GPTVQ hessian contains non-finite values.")
    if not isinstance(kmeans_iters, int) or isinstance(kmeans_iters, bool) or kmeans_iters < 0:
        raise ValueError(
            f"GPTVQ kmeans_iters must be a non-negative integer, got {kmeans_iters!r}."
        )
    if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size <= 0:
        raise ValueError(
            f"GPTVQ block_size must be a positive integer, got {block_size!r}."
        )
    damp_percent = _validate_solver_scalar(damp_percent, "damp_percent", allow_zero=True)
    damp_auto_increment = _validate_solver_scalar(
        damp_auto_increment, "damp_auto_increment"
    )
    groups = validate_gptvq_dims(
        out_features,
        in_features,
        group_rows=group_rows,
        group_columns=group_columns,
        vector_size=vector_size,
        index_bits=index_bits,
    )
    rows_per_group = int(group_rows)
    cols_per_group = int(group_columns)
    vector_dims = int(vector_size)
    index_width = int(index_bits)
    if work_dtype is None:
        work_dtype = (
            torch.float64
            if weight.dtype == torch.float64 or hessian.dtype == torch.float64
            else torch.float32
        )
    else:
        if work_dtype not in (torch.float32, torch.float64):
            raise ValueError(
                f"GPTVQ work_dtype must be float32 or float64, got {work_dtype}."
            )
        if weight.dtype == torch.float64 or hessian.dtype == torch.float64:
            work_dtype = torch.float64
    device = weight.device
    reuse_hessian = (
        owns_hessian
        and hessian.device == device
        and hessian.dtype == work_dtype
    )
    if reuse_hessian:
        hessian_work = hessian.detach()
        original_diagonal = hessian_work.diagonal().clone()
    else:
        hessian_work = _work_copy(hessian, device, work_dtype)
        original_diagonal = None
    # Neutralize dead Hessian columns before factoring; the weight copy is
    # delayed until the factor is released so the two full planes never
    # coexist with the factorization temporary.
    dead_columns = _neutralize_dead_columns(
        hessian_work,
        torch.empty((1, in_features), dtype=work_dtype, device=device),
    )
    u_factor, used_damp = recover_damped_hessian_factor(
        hessian_work,
        damp_percent=damp_percent,
        damp_auto_increment=damp_auto_increment,
        name=name,
    )
    if original_diagonal is not None:
        hessian_work.diagonal().copy_(original_diagonal)
    del hessian_work, original_diagonal
    if u_factor is None:
        raise ValueError(
            f"GPTVQ: Hessian factorization failed for `{name or module_name or '<unnamed>'}`."
        )
    if tuple(u_factor.shape) != (in_features, in_features):
        raise ValueError(
            f"GPTVQ: Hessian factor shape {tuple(u_factor.shape)} does not match "
            f"{(in_features, in_features)}."
        )
    if not bool(torch.isfinite(u_factor).all()):
        raise ValueError("GPTVQ: Hessian factor contains non-finite values.")
    u_diag = torch.diagonal(u_factor)
    if not bool(torch.isfinite(u_diag).all()) or bool((u_diag <= 0).any()):
        raise ValueError("GPTVQ: Hessian factor diagonal must be finite and positive.")
    weight_work = _work_copy(weight, device, work_dtype)
    weight_work.masked_fill_(dead_columns.unsqueeze(0), 0.0)
    del dead_columns
    column_weights = gptvq_distance_weights(u_factor)
    row_blocks = out_features // rows_per_group
    col_blocks = in_features // cols_per_group
    vectors_per_row = cols_per_group // vector_dims
    centroids_count = GPTVQ_CODEBOOK_SIZE
    if row_blocks * col_blocks != groups:
        raise ValueError("GPTVQ: inconsistent group geometry.")
    indices_blocks = torch.empty(
        (row_blocks, col_blocks, rows_per_group, vectors_per_row),
        dtype=torch.uint8,
        device=device,
    )
    tables = torch.empty(
        (row_blocks, col_blocks, centroids_count, vector_dims),
        dtype=torch.int8,
        device=device,
    )
    scales = torch.empty(
        (row_blocks, col_blocks), dtype=torch.float32, device=device
    )
    work = weight_work
    error_block = torch.empty(
        (out_features, cols_per_group), dtype=work_dtype, device=device
    )
    for col_block in range(col_blocks):
        block_start = col_block * cols_per_group
        block_end = block_start + cols_per_group
        block = work[:, block_start:block_end]
        block_vectors = block.reshape(
            row_blocks, rows_per_group, vectors_per_row, vector_dims
        ).reshape(row_blocks, rows_per_group * vectors_per_row, vector_dims)
        pair_weights = column_weights[block_start:block_end].reshape(
            vectors_per_row, vector_dims
        )
        vector_weights = pair_weights.unsqueeze(0).expand(
            rows_per_group, vectors_per_row, vector_dims
        ).reshape(rows_per_group * vectors_per_row, vector_dims)
        decoded_codebooks = torch.empty(
            (row_blocks, centroids_count, vector_dims),
            dtype=work_dtype,
            device=device,
        )
        chunk_size = max(1, int(block_size))
        for chunk_start in range(0, row_blocks, chunk_size):
            chunk_end = min(chunk_start + chunk_size, row_blocks)
            chunk_vectors = block_vectors[chunk_start:chunk_end]
            centroids = mahalanobis_initialize(chunk_vectors, centroids_count)
            for _ in range(kmeans_iters):
                assignments, _ = select_gptvq_indices(
                    chunk_vectors, centroids, vector_weights
                )
                centroids = gptvq_weighted_mean_update(
                    chunk_vectors,
                    assignments,
                    vector_weights,
                    n_centroids=centroids_count,
                )
            table_chunk, scale_chunk = quantize_gptvq_codebook(centroids)
            tables[chunk_start:chunk_end, col_block] = table_chunk
            scales[chunk_start:chunk_end, col_block] = scale_chunk
            decoded_codebooks[chunk_start:chunk_end] = decode_gptvq_codebook(
                table_chunk, scale_chunk, dtype=work_dtype
            )
        for pair_index in range(vectors_per_row):
            column = block_start + pair_index * vector_dims
            pair = work[:, column : column + vector_dims].reshape(
                row_blocks, rows_per_group, vector_dims
            )
            pair_assignments, _ = select_gptvq_indices(
                pair, decoded_codebooks, column_weights[column : column + vector_dims]
            )
            indices_blocks[:, col_block, :, pair_index] = pair_assignments
            gather_index = pair_assignments.unsqueeze(-1).expand(
                -1, -1, vector_dims
            )
            selected = torch.gather(decoded_codebooks, 1, gather_index).reshape(
                out_features, vector_dims
            )
            residual = work[:, column : column + vector_dims] - selected
            error_pair = residual / u_diag[column : column + vector_dims].unsqueeze(0)
            error_block[
                :, column - block_start : column - block_start + vector_dims
            ] = error_pair
            gptvq_apply_compensation(
                work,
                u_factor,
                error_pair,
                column,
                column + vector_dims,
                column + vector_dims,
                block_end,
            )
        gptvq_apply_compensation(
            work,
            u_factor,
            error_block,
            block_start,
            block_end,
            block_end,
            in_features,
        )
    # Release the mutable work plane, factor and block scratch before packing
    # and decoding; views keep the work storage alive if left bound.
    del (
        work,
        u_factor,
        error_block,
        block,
        block_vectors,
        pair,
        pair_weights,
        vector_weights,
        decoded_codebooks,
        column_weights,
        u_diag,
        chunk_vectors,
        centroids,
        table_chunk,
        scale_chunk,
        gather_index,
        selected,
        residual,
        error_pair,
        pair_assignments,
    )
    indices = indices_blocks.reshape(
        groups, rows_per_group, vectors_per_row
    )
    packed = pack_gptvq_indices(indices)
    del indices, indices_blocks
    table_flat = tables.reshape(groups, centroids_count, vector_dims)
    scale_flat = scales.reshape(groups)
    decoded = decode_gptvq_weight(
        packed,
        table_flat,
        scale_flat,
        out_features=out_features,
        in_features=in_features,
        group_rows=rows_per_group,
        group_columns=cols_per_group,
        vector_size=vector_dims,
        index_bits=index_width,
        dtype=work_dtype,
    )
    if not bool(torch.isfinite(decoded).all()):
        raise ValueError("GPTVQ: decoded weight contains non-finite values.")
    loss = _gptvq_loss(weight.detach(), decoded, hessian.detach())
    if not math.isfinite(loss):
        raise ValueError("GPTVQ: computed loss is non-finite.")
    group_bytes = gptvq_group_bytes(
        rows_per_group, cols_per_group, vector_dims, index_width
    )
    payload_bytes = gptvq_payload_bytes(
        out_features,
        in_features,
        group_rows=rows_per_group,
        group_columns=cols_per_group,
        vector_size=vector_dims,
        index_bits=index_width,
    )
    bpw = gptvq_stored_bpw(
        out_features,
        in_features,
        group_rows=rows_per_group,
        group_columns=cols_per_group,
        vector_size=vector_dims,
        index_bits=index_width,
    )
    stats: Dict[str, Any] = {
        "loss": loss,
        "damp": float(used_damp),
        "layout_version": GPTVQ_LAYOUT_VERSION,
        "group_count": int(groups),
        "bpw": float(bpw),
        "payload_bytes": int(payload_bytes),
        "group_bytes": int(group_bytes),
        "kmeans_iters": int(kmeans_iters),
        "block_size": int(block_size),
        "work_dtype": str(work_dtype),
    }
    if name:
        stats["name"] = name
    if module_name:
        stats["module_name"] = module_name
    return GPTVQQuantResult(
        indices=packed,
        codebook=table_flat,
        codebook_scale=scale_flat,
        quantized_weight=decoded,
        in_features=in_features,
        out_features=out_features,
        bits=index_width // vector_dims,
        group_size=rows_per_group * cols_per_group,
        group_rows=rows_per_group,
        group_columns=cols_per_group,
        vector_size=vector_dims,
        index_bits=index_width,
        layout_version=GPTVQ_LAYOUT_VERSION,
        stats=stats,
    )


class GPTVQ:
    """GPTVQ quantizer task for one ``nn.Linear`` / ``Conv1D`` layer."""

    needs_module_output = False

    def __init__(self, module: nn.Module, qcfg: Optional[Any] = None):
        if qcfg is None:
            from .config import GPTVQConfig

            qcfg = GPTVQConfig()
        self.qcfg = qcfg
        if isinstance(module, NamedModule):
            self.module = module.module
            self.name = module.name
        else:
            self.module = module
            self.name = getattr(module, "name", module.__class__.__name__)
        # The looper rebinds module when it materializes the quantization source.
        self._validate_module(self.module)
        weight = self.module.weight
        if isinstance(self.module, Conv1D):
            self.rows, self.columns = weight.shape[1], weight.shape[0]
        else:
            self.rows, self.columns = weight.shape[0], weight.shape[1]
        self.dev = weight.device
        self.nsamples = 0
        self.fwd_counter = 0
        self.lock = threading.Lock()
        self.H: Optional[torch.Tensor] = None
        self._merged_samples = 0
        self._hess_chunks: Dict[torch.device, torch.Tensor] = {}
        self._chunk_counts: Dict[torch.device, int] = {}
        self.fallback = getattr(self.qcfg, "fallback", None)
        self.fallback_used = False
        self.expected_nsamples: Optional[float] = None
        self.quant_result: Optional[GPTVQQuantResult] = None

    @staticmethod
    def _validate_module(module: nn.Module) -> None:
        if not isinstance(module, (nn.Linear, Conv1D)):
            raise ValueError(
                "GPTVQ supports only `nn.Linear` and `gptqmodel_torch.conv1d.Conv1D` layers, got "
                f"`{module.__class__.__name__}`."
            )

    def free(self) -> None:
        with self.lock:
            self.H = None
            self._merged_samples = 0
            self._hess_chunks.clear()
            self._chunk_counts.clear()

    @torch.no_grad()
    def add_batch(
        self,
        inp: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        batch_index: Optional[int] = None,
        row_weights: Optional[torch.Tensor] = None,
    ) -> None:
        """Accumulate raw ``X^T X`` in FP32 per-device chunks."""

        del out, batch_index
        if not isinstance(inp, torch.Tensor) or inp.dim() == 0:
            raise ValueError("GPTVQ.add_batch expects an input with at least one dimension.")
        if inp.shape[-1] != self.columns:
            raise ValueError(
                f"GPTVQ.add_batch expected {self.columns} input features, "
                f"got {inp.shape[-1]}."
            )
        rows = inp.reshape(-1, self.columns).to(torch.float32)
        if not bool(torch.isfinite(rows).all()):
            raise ValueError("GPTVQ.add_batch input contains non-finite values.")
        if row_weights is not None:
            if not isinstance(row_weights, torch.Tensor):
                raise ValueError("GPTVQ.add_batch row_weights must be a tensor.")
            weights = row_weights.reshape(-1).to(
                device=rows.device, dtype=torch.float32
            )
            if weights.numel() != rows.shape[0]:
                raise ValueError(
                    "GPTVQ.add_batch row_weights has "
                    f"{weights.numel()} entries, expected {rows.shape[0]}."
                )
            if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
                raise ValueError(
                    "GPTVQ.add_batch row_weights must be finite and non-negative."
                )
            rows = rows * weights.sqrt().unsqueeze(1)
            if not bool(torch.isfinite(rows).all()):
                raise ValueError(
                    "GPTVQ.add_batch row_weights scale input to non-finite values."
                )
        device = rows.device
        with self.lock:
            self.fwd_counter += 1
            chunk = self._chunk_for(device)
            chunk.addmm_(rows.t(), rows, beta=1.0, alpha=1.0)
            self._chunk_counts[device] = (
                self._chunk_counts.get(device, 0) + rows.shape[0]
            )
            self.nsamples += rows.shape[0]

    def _chunk_for(self, device: torch.device) -> torch.Tensor:
        chunk = self._hess_chunks.get(device)
        if chunk is None:
            chunk = torch.zeros(
                (self.columns, self.columns), dtype=torch.float32, device=device
            )
            self._hess_chunks[device] = chunk
        return chunk

    def _snapshot_locked(self, target: torch.device) -> torch.Tensor:
        pending = sum(self._chunk_counts.values())
        if pending == 0:
            if self.H is not None:
                return safe_move_to(self.H, target, dtype=torch.float32, copy=True)
            return torch.zeros(
                (self.columns, self.columns), dtype=torch.float32, device=target
            )
        chunks = [
            safe_move_to(self._hess_chunks[device], target, dtype=torch.float32)
            for device in sorted(self._hess_chunks, key=_device_reduction_key)
        ]
        old_samples = self._merged_samples
        if self.H is not None and old_samples > 0:
            combined = safe_move_to(self.H, target, dtype=torch.float32, copy=True)
            combined.mul_(float(old_samples))
            if len(chunks) == 1:
                combined.add_(chunks[0], alpha=2.0)
            else:
                raw_new = torch.zeros(
                    (self.columns, self.columns),
                    dtype=torch.float32,
                    device=target,
                )
                for chunk in chunks:
                    raw_new.add_(chunk)
                combined.add_(raw_new, alpha=2.0)
            combined.div_(float(old_samples + pending))
            return combined
        if len(chunks) == 1:
            raw_new = safe_move_to(
                chunks[0], target, dtype=torch.float32, copy=True
            )
        else:
            raw_new = torch.zeros(
                (self.columns, self.columns), dtype=torch.float32, device=target
            )
            for chunk in chunks:
                raw_new.add_(chunk)
        return raw_new.mul_(2.0 / float(pending))

    def _merge_locked(self, target: torch.device) -> torch.Tensor:
        pending = sum(self._chunk_counts.values())
        if pending == 0:
            if self.H is not None:
                return safe_move_to(self.H, target, dtype=torch.float32, copy=True)
            return torch.zeros(
                (self.columns, self.columns), dtype=torch.float32, device=target
            )
        chunks = [
            safe_move_to(self._hess_chunks[device], target, dtype=torch.float32)
            for device in sorted(self._hess_chunks, key=_device_reduction_key)
        ]
        if len(chunks) == 1:
            # The chunk is consumed below, so it can become the merged plane.
            raw_new = chunks[0]
        else:
            raw_new = torch.zeros(
                (self.columns, self.columns), dtype=torch.float32, device=target
            )
            for chunk in chunks:
                raw_new.add_(chunk)
        old_samples = self._merged_samples
        if self.H is not None and old_samples > 0:
            combined = safe_move_to(
                self.H, target, dtype=torch.float32, copy=True
            )
            combined.mul_(float(old_samples))
            combined.add_(raw_new, alpha=2.0)
            combined.div_(float(old_samples + pending))
        else:
            raw_new.mul_(2.0 / float(pending))
            combined = raw_new
        self.H = combined
        self._merged_samples += pending
        self._hess_chunks.clear()
        self._chunk_counts.clear()
        return self.H

    @torch.no_grad()
    def materialize_hessian(
        self, target_device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """Merge calibration chunks into ``H = 2 X^T X / T`` in FP32."""

        target = torch.device(self.dev if target_device is None else target_device)
        with self.lock:
            return self._merge_locked(target)

    @torch.no_grad()
    def finalize_hessian(
        self, target_device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """Finalize and return the scaled Hessian."""

        return self.materialize_hessian(target_device)

    @torch.no_grad()
    def snapshot_hessian(
        self, target_device: Optional[torch.device] = None
    ) -> torch.Tensor:
        """Return a scaled Hessian copy without consuming live capture state."""

        target = torch.device(self.dev if target_device is None else target_device)
        with self.lock:
            return self._snapshot_locked(target)

    def adopt_hessian_from(self, leader: "GPTVQ") -> None:
        """Replace this task's Hessian with a private copy from ``leader``."""

        if leader is self:
            return
        if leader.columns != self.columns:
            raise ValueError(
                f"GPTVQ: cannot share a Hessian from `{leader.name}` "
                f"({leader.columns} columns) with `{self.name}` ({self.columns} columns)."
            )
        with leader.lock:
            snapshot = leader._snapshot_locked(self.dev)
            total = leader._merged_samples + sum(leader._chunk_counts.values())
            nsamples = leader.nsamples
            fwd_counter = leader.fwd_counter
        with self.lock:
            self.H = snapshot if total > 0 else None
            self._merged_samples = total
            self.nsamples = nsamples
            self.fwd_counter = fwd_counter
            self._hess_chunks.clear()
            self._chunk_counts.clear()

    def _layer_weight(self) -> torch.Tensor:
        weight = self.module.weight.detach()
        if isinstance(self.module, Conv1D):
            weight = weight.t()
        return weight

    def _target_dtype(self) -> torch.dtype:
        dtype = self.module.weight.dtype
        if dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            return dtype
        return torch.float32

    def _use_fallback(self) -> bool:
        return should_use_fallback(
            self.fallback, float(self.nsamples), self.expected_nsamples
        )

    @torch.no_grad()
    def quantize(self) -> tuple[GPTVQQuantResult, float, float]:
        """Run GPTVQ and return ``(result, duration_seconds, loss)``."""

        start = time.time()
        fallback = self._use_fallback()
        if self.nsamples == 0 and not fallback:
            raise ValueError(
                f"GPTVQ: `{self.name}` has no calibration samples; refusing an empty solve."
            )
        hessian = None if fallback else self.materialize_hessian(self.dev)
        weight = self._layer_weight().to(self.dev)
        result, loss = self.quantize_weight(weight, hessian, owns_hessian=True)
        duration = time.time() - start
        result.stats["loss"] = float(loss)
        result.stats["nsamples"] = int(self.nsamples)
        result.stats["duration"] = float(duration)
        self.quant_result = result
        return result, duration, loss

    @torch.no_grad()
    def quantize_weight(
        self,
        weight: torch.Tensor,
        hessian: Optional[torch.Tensor],
        target_dtype: Optional[torch.dtype] = None,
        *,
        owns_hessian: bool = False,
    ) -> tuple[GPTVQQuantResult, float]:
        """Quantize one ``[out, in]`` weight with an optional calibration Hessian."""

        target_dtype = self._target_dtype() if target_dtype is None else target_dtype
        if target_dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            raise ValueError(
                f"GPTVQ target_dtype must be float16/bfloat16/float32/float64, got {target_dtype}."
            )
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            raise ValueError("GPTVQ quantize_weight expects a 2-D weight tensor.")
        device = weight.device
        qcfg = self.qcfg
        self.fallback_used = False
        fallback_requested = self._use_fallback()
        if fallback_requested:
            self.fallback_used = True
            log.warn(
                f"GPTVQ: `{self.name}` observed {self.nsamples} calibration tokens, "
                f"below the configured fallback {self.fallback!r}; using an identity Hessian."
            )
            hessian_dtype = (
                torch.float64 if weight.dtype == torch.float64 else torch.float32
            )
            hessian = torch.eye(
                weight.shape[1], dtype=hessian_dtype, device=device
            )
        else:
            if hessian is None:
                raise ValueError("GPTVQ requires a calibration Hessian.")
            if not isinstance(hessian, torch.Tensor) or hessian.ndim != 2:
                raise ValueError("GPTVQ Hessian must be a 2-D tensor.")
            hessian = hessian.detach()
            if not bool(torch.isfinite(hessian).all()):
                raise ValueError(
                    f"GPTVQ: `{self.name}` has a non-finite Hessian; refusing to "
                    "quantize with invalid calibration statistics."
                )
        layout_version = getattr(qcfg, "layout_version", GPTVQ_LAYOUT_VERSION)
        if layout_version != GPTVQ_LAYOUT_VERSION:
            raise ValueError(
                f"GPTVQ: unsupported layout_version {layout_version!r}."
            )
        bits = int(getattr(qcfg, "bits", 2))
        if bits != 2:
            raise ValueError(f"GPTVQ: bits must be 2, got {bits!r}.")
        damp_percent = getattr(qcfg, "damp_percent", 0.01)
        if damp_percent is None:
            damp_percent = 0.01
        damp_auto_increment = getattr(qcfg, "damp_auto_increment", 0.0)
        if damp_auto_increment is None:
            damp_auto_increment = 0.0
        group_rows = int(getattr(qcfg, "group_rows", GPTVQ_GROUP_ROWS))
        group_columns = int(getattr(qcfg, "group_columns", GPTVQ_GROUP_COLUMNS))
        group_size = int(getattr(qcfg, "group_size", GPTVQ_GROUP_SIZE))
        if group_size != group_rows * group_columns:
            raise ValueError(
                f"GPTVQ: group_size must equal group_rows * group_columns "
                f"({group_rows * group_columns}), got {group_size}."
            )
        vector_size = int(getattr(qcfg, "vector_size", GPTVQ_VECTOR_SIZE))
        index_bits = int(getattr(qcfg, "index_bits", GPTVQ_INDEX_BITS))
        kmeans_iters = getattr(qcfg, "kmeans_iters", 100)
        if kmeans_iters is None:
            kmeans_iters = 100
        block_size = getattr(qcfg, "block_size", 128)
        if block_size is None:
            block_size = 128
        if torch.amp.is_autocast_available(device.type):
            autocast_context = torch.autocast(
                device_type=device.type, enabled=False
            )
        else:
            autocast_context = contextlib.nullcontext()
        with autocast_context:
            result = solve_gptvq_weight(
                weight,
                hessian,
                damp_percent=float(damp_percent),
                damp_auto_increment=float(damp_auto_increment),
                group_rows=group_rows,
                group_columns=group_columns,
                vector_size=vector_size,
                index_bits=index_bits,
                kmeans_iters=int(kmeans_iters),
                block_size=int(block_size),
                work_dtype=None,
                name=str(self.name),
                module_name=str(getattr(self.module, "name", None) or self.name),
                owns_hessian=owns_hessian,
            )
        result.stats["fallback"] = bool(self.fallback_used)
        decoded = result.quantized_weight
        if decoded is not None:
            decoded = decoded.to(target_dtype)
            if not bool(torch.isfinite(decoded).all()):
                raise ValueError(
                    "GPTVQ: decoded weight overflows the target replay dtype."
                )
            result.quantized_weight = decoded
        loss = float(result.stats["loss"])
        return result, loss
