# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""RPTQ channel clustering and per-cluster affine weight solver."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from gptqmodel_torch.conv1d import Conv1D

from ..looper.named_module import NamedModule
from ..utils.fallback import should_use_fallback
from ..utils.logger import setup_logger
from ..utils.p2p import safe_move_to
from .config import RPTQConfig
from .device_order import device_reduction_key as _device_reduction_key
from .gptq import native_correction_precision, recover_damped_hessian_factor
from .rptq_codec import (
    LAYOUT_ID,
    SUPPORTED_ACTIVATION_BITS,
    SUPPORTED_BITS,
    fit_affine_params,
    fit_affine_params_with_zero,
    pack_codes,
    payload_bytes,
    quantize_affine,
    unpack_codes,
)


log = setup_logger()

_RPTQ_CHUNK_VALUES = 1 << 19


def _permute_weight_rows(
    weight: torch.Tensor,
    perm: torch.Tensor,
    work_dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    rows, columns = int(weight.shape[0]), int(weight.shape[1])
    source = weight.detach()
    source_perm = perm.to(device=source.device, dtype=torch.int64)
    out = torch.empty((rows, columns), dtype=work_dtype, device=device)
    rows_per_chunk = max(1, min(rows, _RPTQ_CHUNK_VALUES // max(1, columns)))
    for start in range(0, rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, rows)
        out[start:stop] = source[start:stop, source_perm].to(
            device=device, dtype=work_dtype
        )
    return out


def _permute_square_rows(
    matrix: torch.Tensor,
    perm: torch.Tensor,
    work_dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    columns = int(matrix.shape[0])
    source = matrix.detach()
    source_perm = perm.to(device=source.device, dtype=torch.int64)
    out = torch.empty((columns, columns), dtype=work_dtype, device=device)
    rows_per_chunk = max(1, min(columns, _RPTQ_CHUNK_VALUES // max(1, columns)))
    for start in range(0, columns, rows_per_chunk):
        stop = min(start + rows_per_chunk, columns)
        chunk = source.index_select(0, source_perm[start:stop])
        chunk = chunk.index_select(1, source_perm)
        out[start:stop] = chunk.to(device=device, dtype=work_dtype)
    return out


@dataclass(frozen=True)
class ClusterPlan:
    """Canonical channel permutation and non-empty cluster boundaries."""

    perm: torch.Tensor
    bounds: torch.Tensor
    iterations: int


@dataclass
class RPTQQuantResult:
    """Packed payload and reconstruction for one RPTQ linear projection."""

    codes: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor
    perm: torch.Tensor
    bounds: torch.Tensor
    act_scales: torch.Tensor
    act_zeros: torch.Tensor
    quantized_weight: torch.Tensor
    in_features: int
    out_features: int
    bits: int
    activation_bits: int
    activation_dynamic: bool
    clusters: int
    stats: Dict[str, Any]


def _validate_channel_stats(channel_min: torch.Tensor, channel_max: torch.Tensor) -> int:
    if not isinstance(channel_min, torch.Tensor) or not isinstance(channel_max, torch.Tensor):
        raise TypeError("RPTQ channel statistics must be torch tensors.")
    if channel_min.ndim != 1 or channel_max.ndim != 1:
        raise ValueError("RPTQ channel statistics must be one-dimensional.")
    if channel_min.shape != channel_max.shape:
        raise ValueError("RPTQ channel min/max must have identical shapes.")
    width = int(channel_min.numel())
    if width <= 0:
        raise ValueError("RPTQ channel statistics must be non-empty.")
    if not bool(torch.isfinite(channel_min).all()) or not bool(torch.isfinite(channel_max).all()):
        raise ValueError("RPTQ channel statistics must be finite.")
    if bool((channel_max < channel_min).any()):
        raise ValueError("RPTQ channel maximum must not be below its minimum.")
    return width


def _empty_cluster_reassign(
    labels: torch.Tensor,
    distances: torch.Tensor,
    clusters: int,
) -> torch.Tensor:
    """Deterministically give each empty cluster a point from a multi-point one."""

    labels = labels.clone()
    counts = torch.bincount(labels, minlength=clusters)
    empty = torch.nonzero(counts == 0, as_tuple=False).flatten().tolist()
    for target in empty:
        counts = torch.bincount(labels, minlength=clusters)
        donor = -1
        donor_distance = -1.0
        for point in range(labels.numel()):
            cluster = int(labels[point])
            if int(counts[cluster]) <= 1:
                continue
            distance = float(distances[point, cluster])
            if distance > donor_distance:
                donor_distance = distance
                donor = point
        if donor < 0:
            raise ValueError(
                "RPTQ clustering could not keep every cluster non-empty; "
                f"clusters={clusters}, channels={labels.numel()}."
            )
        labels[donor] = target
    return labels


def cluster_channels(
    channel_min: torch.Tensor,
    channel_max: torch.Tensor,
    clusters: int,
    *,
    iters: int = 25,
    seed: int = 0,
) -> ClusterPlan:
    """Deterministically cluster channels by their ``(min, max)`` feature.

    Clustering runs on CPU in float64.  Cluster identifiers are canonicalized
    by first occurrence in original channel order, and within each cluster
    channels keep their original order.  Empty clusters are deterministically
    filled from the largest-distance member of a multi-member cluster.
    """

    width = _validate_channel_stats(channel_min, channel_max)
    if isinstance(clusters, bool) or not isinstance(clusters, int) or clusters <= 0:
        raise ValueError(f"RPTQ clusters must be a positive integer, got {clusters!r}.")
    if clusters > width:
        raise ValueError(
            f"RPTQ clusters ({clusters}) cannot exceed in_features ({width})."
        )
    if isinstance(iters, bool) or not isinstance(iters, int) or iters <= 0:
        raise ValueError(f"RPTQ cluster iterations must be a positive integer, got {iters!r}.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"RPTQ cluster seed must be a non-negative integer, got {seed!r}.")

    low = channel_min.detach().to(device="cpu", dtype=torch.float64)
    high = channel_max.detach().to(device="cpu", dtype=torch.float64)
    features = torch.stack((low, high), dim=1)

    if clusters == 1:
        perm = torch.arange(width, dtype=torch.int64)
        bounds = torch.tensor([0, width], dtype=torch.int64)
        return ClusterPlan(perm=perm, bounds=bounds, iterations=0)

    all_equal = bool(torch.equal(features, features[0:1].expand_as(features)))
    if all_equal:
        base, extra = divmod(width, clusters)
        sizes = [base + (1 if index < extra else 0) for index in range(clusters)]
        labels = torch.cat(
            [torch.full((size,), index, dtype=torch.int64) for index, size in enumerate(sizes)]
        )
        perm = torch.arange(width, dtype=torch.int64)
        bounds = torch.tensor([0, *torch.cumsum(torch.tensor(sizes), 0).tolist()], dtype=torch.int64)
        return ClusterPlan(perm=perm, bounds=bounds, iterations=0)

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    first = int(torch.randint(0, width, (1,), generator=generator).item())
    centers = torch.empty((clusters, 2), dtype=torch.float64)
    chosen = {first}
    centers[0] = features[first]
    nearest = ((features - centers[0]) ** 2).sum(dim=1)
    for center_index in range(1, clusters):
        total = nearest.sum()
        if bool(total > 0):
            weights = nearest / total
            chosen_index = int(
                torch.multinomial(weights, 1, generator=generator).item()
            )
        else:
            remaining = [index for index in range(width) if index not in chosen]
            if not remaining:
                raise ValueError("RPTQ clustering ran out of distinct initial channels.")
            chosen_index = remaining[0]
        chosen.add(chosen_index)
        centers[center_index] = features[chosen_index]
        nearest = torch.minimum(
            nearest,
            ((features - centers[center_index]) ** 2).sum(dim=1),
        )

    labels = torch.full((width,), -1, dtype=torch.int64)
    iterations = 0
    for iteration in range(1, iters + 1):
        iterations = iteration
        distances = ((features[:, None, :] - centers[None, :, :]) ** 2).sum(dim=2)
        assigned = distances.argmin(dim=1)
        assigned = _empty_cluster_reassign(assigned, distances, clusters)
        if bool(torch.equal(assigned, labels)):
            labels = assigned
            break
        labels = assigned
        for cluster_index in range(clusters):
            members = features[labels == cluster_index]
            centers[cluster_index] = members.mean(dim=0)

    canonical = torch.empty(width, dtype=torch.int64)
    mapping: Dict[int, int] = {}
    for index, label in enumerate(labels.tolist()):
        if label not in mapping:
            mapping[label] = len(mapping)
        canonical[index] = mapping[label]
    if len(mapping) != clusters:
        raise ValueError(
            f"RPTQ clustering produced {len(mapping)} non-empty clusters, expected {clusters}."
        )
    perm = torch.argsort(canonical, stable=True)
    counts = torch.bincount(canonical, minlength=clusters)
    if bool((counts <= 0).any()):
        raise ValueError("RPTQ clustering produced an empty cluster.")
    cumulative = torch.cumsum(counts, dim=0)
    bounds = torch.cat((torch.zeros(1, dtype=torch.int64), cumulative))
    return ClusterPlan(perm=perm, bounds=bounds, iterations=iterations)


def _cluster_column_map(bounds: torch.Tensor, clusters: int, device: torch.device) -> torch.Tensor:
    sizes = (bounds[1:] - bounds[:-1]).to(device=device, dtype=torch.int64)
    return torch.repeat_interleave(
        torch.arange(clusters, dtype=torch.int64, device=device), sizes
    )


def _fit_cluster_grid(
    segment: torch.Tensor,
    bits: int,
    cluster_dead: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    low = segment.amin(dim=1)
    high = segment.amax(dim=1)
    if cluster_dead is not None and bool(cluster_dead.any()):
        return fit_affine_params_with_zero(low, high, bits)
    return fit_affine_params(low, high, bits)


def _fit_cluster_grids(
    weight_perm: torch.Tensor,
    bounds: torch.Tensor,
    bits: int,
    dead_columns: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = int(weight_perm.shape[0])
    clusters = int(bounds.numel() - 1)
    device = weight_perm.device
    scales = torch.empty((rows, clusters), dtype=torch.float16, device=device)
    zeros = torch.empty((rows, clusters), dtype=torch.int16, device=device)
    for cluster in range(clusters):
        start = int(bounds[cluster])
        stop = int(bounds[cluster + 1])
        cluster_dead = dead_columns[start:stop] if dead_columns is not None else None
        scale, zero = _fit_cluster_grid(
            weight_perm[:, start:stop], bits, cluster_dead
        )
        scales[:, cluster] = scale
        zeros[:, cluster] = zero
    return scales, zeros


def _fit_activation_grids(
    channel_min: torch.Tensor,
    channel_max: torch.Tensor,
    perm: torch.Tensor,
    bounds: torch.Tensor,
    activation_bits: int,
    activation_dynamic: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    clusters = int(bounds.numel() - 1)
    device = channel_min.device
    if activation_bits == 16 or activation_dynamic:
        return (
            torch.ones(clusters, dtype=torch.float16, device=device),
            torch.zeros(clusters, dtype=torch.int16, device=device),
        )
    permuted_min = channel_min[perm]
    permuted_max = channel_max[perm]
    act_scales = torch.empty(clusters, dtype=torch.float16, device=device)
    act_zeros = torch.empty(clusters, dtype=torch.int16, device=device)
    for cluster in range(clusters):
        start = int(bounds[cluster])
        stop = int(bounds[cluster + 1])
        low = permuted_min[start:stop].amin()
        high = permuted_max[start:stop].amax()
        scale, zero = fit_affine_params(
            low.reshape(1), high.reshape(1), activation_bits, activation=True
        )
        act_scales[cluster] = scale[0]
        act_zeros[cluster] = zero[0]
    return act_scales, act_zeros


def _quantize_rtn(
    weight_perm: torch.Tensor,
    bounds: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    bits: int,
) -> torch.Tensor:
    rows, columns = weight_perm.shape
    codes = torch.empty((rows, columns), dtype=torch.int32, device=weight_perm.device)
    clusters = int(bounds.numel() - 1)
    for cluster in range(clusters):
        start = int(bounds[cluster])
        stop = int(bounds[cluster + 1])
        codes[:, start:stop] = quantize_affine(
            weight_perm[:, start:stop],
            scales[:, cluster : cluster + 1],
            zeros[:, cluster : cluster + 1],
            bits,
        )
    return codes


def _quantize_gptq_columns(
    weight_perm: torch.Tensor,
    hessian_perm: torch.Tensor,
    bounds: torch.Tensor,
    bits: int,
    dead_columns: Optional[torch.Tensor],
    *,
    blocksize: int,
    damping: float,
    damp_auto_increment: float,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """GPTQ error feedback with a per-cluster grid refit at each cluster entry.

    Standard GPTQ refits the group grid from the current (error-adjusted)
    weights at every group boundary.  RPTQ clusters play the role of groups:
    the grid for a cluster is fitted from ``work_weight`` when that cluster is
    entered, and blocks never cross a cluster boundary.
    """

    rows, columns = weight_perm.shape
    clusters = int(bounds.numel() - 1)
    # The solver owns its permuted weight and Hessian buffers; solve_rptq_weight
    # hands over freshly allocated copies and discards them after the solve.
    work_weight = weight_perm
    work_hessian = hessian_perm
    factor, used_damp = recover_damped_hessian_factor(
        work_hessian,
        damp_percent=float(damping),
        damp_auto_increment=float(damp_auto_increment),
        name=name,
    )
    if factor is None:
        raise RuntimeError(
            f"RPTQ: Hessian factorization failed for `{name}` with "
            f"damp_percent={damping} and damp_auto_increment={damp_auto_increment}; "
            "refusing a silent RTN fallback."
        )
    if not bool(torch.isfinite(factor).all()):
        raise RuntimeError(f"RPTQ: Hessian inverse factor is non-finite for `{name}`.")
    factor = factor.to(device=work_weight.device, dtype=work_weight.dtype)

    code_lo = -(1 << (bits - 1))
    code_hi = (1 << (bits - 1)) - 1
    codes = torch.zeros((rows, columns), dtype=torch.int32, device=work_weight.device)
    scales = torch.empty(
        (rows, clusters), dtype=torch.float16, device=work_weight.device
    )
    zeros = torch.empty(
        (rows, clusters), dtype=torch.int16, device=work_weight.device
    )
    bounds_list = [int(value) for value in bounds.tolist()]
    blocksize = max(1, int(blocksize))
    for cluster in range(clusters):
        start = bounds_list[cluster]
        stop = bounds_list[cluster + 1]
        cluster_dead = dead_columns[start:stop] if dead_columns is not None else None
        scale, zero = _fit_cluster_grid(
            work_weight[:, start:stop], bits, cluster_dead
        )
        scales[:, cluster] = scale
        zeros[:, cluster] = zero
        scale_col = scale.to(device=work_weight.device, dtype=work_weight.dtype)
        zero_col = zero.to(device=work_weight.device, dtype=work_weight.dtype)
        for block_start in range(start, stop, blocksize):
            block_stop = min(block_start + blocksize, stop)
            count = block_stop - block_start
            block_weight = work_weight[:, block_start:block_stop].clone()
            block_error = torch.zeros_like(block_weight)
            block_factor = factor[block_start:block_stop, block_start:block_stop]
            for local in range(count):
                column = block_start + local
                w = block_weight[:, local]
                q_codes = (torch.round(w / scale_col) + zero_col).clamp(
                    min=code_lo, max=code_hi
                ).to(torch.int32)
                codes[:, column] = q_codes
                q_value = scale_col * (q_codes.to(work_weight.dtype) - zero_col)
                error = w - q_value
                diagonal = block_factor[local, local]
                delta = error / diagonal
                block_error[:, local] = delta
                if local + 1 < count:
                    block_weight[:, local + 1 :] -= (
                        delta.unsqueeze(1) * block_factor[local, local + 1 :]
                    )
            if block_stop < columns:
                work_weight[:, block_stop:] -= block_error @ factor[
                    block_start:block_stop, block_stop:
                ]
    return codes, scales, zeros, {
        "damp": float(used_damp),
        "hessian_mode": "full",
    }


def _quantize_gptq_clusters(
    weight_perm: torch.Tensor,
    hessian_perm: torch.Tensor,
    bounds: torch.Tensor,
    bits: int,
    dead_columns: Optional[torch.Tensor],
    *,
    blocksize: int,
    damping: float,
    damp_auto_increment: float,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """GPTQ error feedback independently inside each input cluster."""

    rows, columns = weight_perm.shape
    clusters = int(bounds.numel() - 1)
    codes = torch.zeros((rows, columns), dtype=torch.int32, device=weight_perm.device)
    scales = torch.empty(
        (rows, clusters), dtype=torch.float16, device=weight_perm.device
    )
    zeros = torch.empty(
        (rows, clusters), dtype=torch.int16, device=weight_perm.device
    )
    code_lo = -(1 << (bits - 1))
    code_hi = (1 << (bits - 1)) - 1
    used_damps = []
    bounds_list = [int(value) for value in bounds.tolist()]
    block_size = max(1, int(blocksize))
    for cluster in range(clusters):
        start = bounds_list[cluster]
        stop = bounds_list[cluster + 1]
        width = stop - start
        sub_weight = weight_perm[:, start:stop].clone()
        sub_hessian = hessian_perm[start:stop, start:stop].clone()
        factor, used_damp = recover_damped_hessian_factor(
            sub_hessian,
            damp_percent=float(damping),
            damp_auto_increment=float(damp_auto_increment),
            name=f"{name}[cluster {cluster}]",
        )
        if factor is None:
            raise RuntimeError(
                f"RPTQ: per-cluster Hessian factorization failed for `{name}` "
                f"cluster {cluster}; refusing a silent RTN fallback."
            )
        factor = factor.to(device=sub_weight.device, dtype=sub_weight.dtype)
        used_damps.append(float(used_damp))
        cluster_dead = dead_columns[start:stop] if dead_columns is not None else None
        scale, zero = _fit_cluster_grid(sub_weight, bits, cluster_dead)
        scales[:, cluster] = scale
        zeros[:, cluster] = zero
        scale_col = scale.to(device=sub_weight.device, dtype=sub_weight.dtype)
        zero_col = zero.to(device=sub_weight.device, dtype=sub_weight.dtype)
        for block_start in range(0, width, block_size):
            block_stop = min(block_start + block_size, width)
            count = block_stop - block_start
            block_weight = sub_weight[:, block_start:block_stop].clone()
            block_error = torch.zeros_like(block_weight)
            block_factor = factor[block_start:block_stop, block_start:block_stop]
            for local in range(count):
                w = block_weight[:, local]
                q_codes = (torch.round(w / scale_col) + zero_col).clamp(
                    min=code_lo, max=code_hi
                ).to(torch.int32)
                codes[:, start + block_start + local] = q_codes
                q_value = scale_col * (q_codes.to(sub_weight.dtype) - zero_col)
                error = w - q_value
                delta = error / block_factor[local, local]
                block_error[:, local] = delta
                if local + 1 < count:
                    block_weight[:, local + 1 :] -= (
                        delta.unsqueeze(1) * block_factor[local, local + 1 :]
                    )
            if block_stop < width:
                sub_weight[:, block_stop:] -= block_error @ factor[
                    block_start:block_stop, block_stop:
                ]
    return codes, scales, zeros, {
        "damp": float(max(used_damps)) if used_damps else 0.0,
        "hessian_mode": "block",
    }


def solve_rptq_weight(
    weight: torch.Tensor,
    hessian: Optional[torch.Tensor],
    channel_min: torch.Tensor,
    channel_max: torch.Tensor,
    *,
    bits: int = 4,
    activation_bits: int = 4,
    activation_dynamic: bool = True,
    clusters: int = 32,
    solver: str = "gptq",
    hessian_mode: str = "full",
    damping: float = 0.01,
    damp_auto_increment: float = 0.0,
    blocksize: int = 128,
    cluster_iters: int = 25,
    cluster_seed: int = 0,
    name: str = "",
    bias: bool = False,
) -> RPTQQuantResult:
    """Quantize one ``[out, in]`` weight with RPTQ and return its payload."""

    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError("RPTQ weight must be a two-dimensional torch tensor.")
    rows, columns = int(weight.shape[0]), int(weight.shape[1])
    if rows <= 0 or columns <= 0:
        raise ValueError("RPTQ weight must have positive dimensions.")
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in SUPPORTED_BITS:
        raise ValueError(f"RPTQ bits must be one of {SUPPORTED_BITS}, got {bits!r}.")
    if (
        isinstance(activation_bits, bool)
        or not isinstance(activation_bits, int)
        or activation_bits not in SUPPORTED_ACTIVATION_BITS
    ):
        raise ValueError(
            f"RPTQ activation_bits must be one of {SUPPORTED_ACTIVATION_BITS}, got {activation_bits!r}."
        )
    if not isinstance(activation_dynamic, bool):
        raise TypeError(
            "RPTQ activation_dynamic must be a bool, got "
            f"{type(activation_dynamic).__name__} ({activation_dynamic!r})."
        )
    if solver not in ("gptq", "rtn"):
        raise ValueError(f"RPTQ solver must be 'gptq' or 'rtn', got {solver!r}.")
    if hessian_mode not in ("full", "block"):
        raise ValueError(f"RPTQ hessian_mode must be 'full' or 'block', got {hessian_mode!r}.")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("RPTQ weight contains non-finite values.")
    width = _validate_channel_stats(channel_min, channel_max)
    if width != columns:
        raise ValueError(
            f"RPTQ channel statistics width {width} does not match weight columns {columns}."
        )
    if isinstance(damping, bool) or not isinstance(damping, (int, float)):
        raise ValueError("RPTQ damping must be a finite non-negative number.")
    if not math.isfinite(float(damping)) or damping < 0 or damping >= 1:
        raise ValueError("RPTQ damping must be in [0, 1).")
    if isinstance(damp_auto_increment, bool) or not isinstance(damp_auto_increment, (int, float)):
        raise ValueError("RPTQ damp_auto_increment must be non-negative.")
    if not math.isfinite(float(damp_auto_increment)) or damp_auto_increment < 0:
        raise ValueError("RPTQ damp_auto_increment must be non-negative.")
    if isinstance(blocksize, bool) or not isinstance(blocksize, int) or blocksize <= 0:
        raise ValueError("RPTQ blocksize must be a positive integer.")

    device = weight.device
    plan = cluster_channels(
        channel_min,
        channel_max,
        clusters,
        iters=cluster_iters,
        seed=cluster_seed,
    )
    perm = plan.perm.to(device=device, dtype=torch.int64)

    work_dtype = torch.float64 if weight.dtype == torch.float64 else torch.float32
    weight_perm = _permute_weight_rows(weight, perm, work_dtype, device)
    bounds = plan.bounds
    if hessian is not None:
        if not isinstance(hessian, torch.Tensor) or hessian.ndim != 2:
            raise ValueError("RPTQ Hessian must be a two-dimensional torch tensor.")
        if tuple(hessian.shape) != (columns, columns):
            raise ValueError(
                f"RPTQ Hessian must have shape {(columns, columns)}, got {tuple(hessian.shape)}."
            )
        if not bool(torch.isfinite(hessian).all()):
            raise ValueError("RPTQ Hessian contains non-finite values.")
    if solver == "gptq":
        if hessian is None:
            raise ValueError("RPTQ GPTQ solver requires a calibration Hessian.")
    dead_columns = None
    if solver == "gptq":
        hessian_perm = _permute_square_rows(hessian, perm, work_dtype, device)
        # Zero dead columns before fitting each cluster's affine grid so the
        # grid can represent the zeroed weight exactly.
        dead_count = 0
        if hessian_mode == "full":
            diagonal = torch.diagonal(hessian_perm)
            dead_diag = diagonal == 0
            if bool(dead_diag.any()):
                dead_count = int(dead_diag.sum().item())
                dead_columns = dead_diag
                diagonal.masked_fill_(dead_diag, 1.0)
                weight_perm.masked_fill_(dead_diag.unsqueeze(0), 0.0)
        else:
            dead_mask = torch.zeros(columns, dtype=torch.bool, device=device)
            for cluster in range(clusters):
                start = int(bounds[cluster])
                stop = int(bounds[cluster + 1])
                indices = torch.arange(start, stop, device=device, dtype=torch.int64)
                diag = hessian_perm[indices, indices]
                dead = diag == 0
                if bool(dead.any()):
                    dead_count += int(dead.sum().item())
                    dead_mask[start:stop] = dead
                    hessian_perm[indices, indices] = torch.where(
                        dead, torch.ones_like(diag), diag
                    )
                    weight_perm[:, start:stop].masked_fill_(dead.unsqueeze(0), 0.0)
            dead_columns = dead_mask

    act_scales, act_zeros = _fit_activation_grids(
        channel_min.to(device=device),
        channel_max.to(device=device),
        perm,
        bounds,
        activation_bits,
        activation_dynamic,
    )

    stats: Dict[str, Any] = {
        "layout_version": LAYOUT_ID,
        "clusters": clusters,
        "cluster_iterations": plan.iterations,
        "solver": solver,
        "activation_dynamic": activation_dynamic,
    }
    if solver == "rtn":
        scales, zeros = _fit_cluster_grids(
            weight_perm, bounds, bits, dead_columns=dead_columns
        )
        codes_perm = _quantize_rtn(weight_perm, bounds, scales, zeros, bits)
        stats["damp"] = 0.0
        stats["dead_columns"] = 0
        stats["hessian_mode"] = "none"
    else:
        if hessian_mode == "full":
            codes_perm, scales, zeros, extra = _quantize_gptq_columns(
                weight_perm,
                hessian_perm,
                bounds,
                bits,
                dead_columns,
                blocksize=blocksize,
                damping=float(damping),
                damp_auto_increment=float(damp_auto_increment),
                name=name or "rptq",
            )
        else:
            codes_perm, scales, zeros, extra = _quantize_gptq_clusters(
                weight_perm,
                hessian_perm,
                bounds,
                bits,
                dead_columns,
                blocksize=blocksize,
                damping=float(damping),
                damp_auto_increment=float(damp_auto_increment),
                name=name or "rptq",
            )
        stats.update(extra)
        stats["dead_columns"] = dead_count

    del weight_perm
    if solver == "gptq":
        del hessian_perm

    cluster_of_column = _cluster_column_map(bounds, clusters, device)
    quantized_weight = torch.empty(
        (rows, columns), dtype=weight.dtype, device=device
    )
    rows_per_chunk = max(1, _RPTQ_CHUNK_VALUES // max(1, columns))
    cols_per_chunk = max(1, _RPTQ_CHUNK_VALUES // max(1, columns))
    sum_squared = torch.zeros((), dtype=torch.float64, device=device)
    projection_sum = torch.zeros((), dtype=torch.float64, device=device)
    for start in range(0, rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, rows)
        scale_cols = scales[start:stop].to(
            device=device, dtype=work_dtype
        )[:, cluster_of_column]
        zero_cols = zeros[start:stop].to(
            device=device, dtype=work_dtype
        )[:, cluster_of_column]
        decoded_perm = scale_cols * (
            codes_perm[start:stop].to(work_dtype) - zero_cols
        )
        decoded_original = torch.empty(
            (stop - start, columns), dtype=work_dtype, device=device
        )
        decoded_original[:, perm] = decoded_perm
        quantized_weight[start:stop] = decoded_original.to(dtype=weight.dtype)
        error = decoded_original.to(torch.float64) - weight[start:stop].to(
            device=device, dtype=torch.float64
        )
        sum_squared = sum_squared + error.square().sum()
        if hessian is not None:
            for col_start in range(0, columns, cols_per_chunk):
                col_stop = min(col_start + cols_per_chunk, columns)
                h_chunk = hessian[:, col_start:col_stop].to(
                    device=device, dtype=torch.float64
                )
                projection_sum = projection_sum + (
                    (error @ h_chunk) * error[:, col_start:col_stop]
                ).sum()
    del decoded_perm, decoded_original, error, scale_cols, zero_cols
    if hessian is not None:
        del h_chunk
    stats["weight_mse"] = float(sum_squared.item()) / float(rows * columns)
    if hessian is not None:
        stats["projection"] = float(projection_sum.item())

    packed_gpu = pack_codes(codes_perm, bits)
    del codes_perm
    packed = packed_gpu.to(device="cpu")
    del packed_gpu
    scales_cpu = scales.to(device="cpu")
    zeros_cpu = zeros.to(device="cpu")
    perm_cpu = plan.perm.to(torch.int32)
    bounds_cpu = bounds.to(torch.int32)
    act_scales_cpu = act_scales.to(device="cpu")
    act_zeros_cpu = act_zeros.to(device="cpu")
    stats["payload_bytes"] = payload_bytes(
        rows,
        columns,
        clusters,
        bits,
        activation_bits=activation_bits,
        bias=bias,
    )

    return RPTQQuantResult(
        codes=packed,
        scales=scales_cpu,
        zeros=zeros_cpu,
        perm=perm_cpu,
        bounds=bounds_cpu,
        act_scales=act_scales_cpu,
        act_zeros=act_zeros_cpu,
        quantized_weight=quantized_weight.to(device=weight.device),
        in_features=columns,
        out_features=rows,
        bits=int(bits),
        activation_bits=int(activation_bits),
        activation_dynamic=activation_dynamic,
        clusters=int(clusters),
        stats=stats,
    )


def unpack_weight_codes(result: RPTQQuantResult) -> torch.Tensor:
    """Return signed codes ``[out, in]`` in cluster-reordered order."""

    return unpack_codes(
        result.codes,
        result.out_features,
        result.in_features,
        result.bits,
    )


def decode_result_weight(result: RPTQQuantResult, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Decode an RPTQ result into original input-column order."""

    rows = int(result.out_features)
    columns = int(result.in_features)
    device = result.codes.device
    cluster_of_column = _cluster_column_map(
        result.bounds, result.clusters, device
    )
    perm = result.perm.to(device=device, dtype=torch.int64)
    original = torch.empty((rows, columns), dtype=dtype, device=device)
    rows_per_chunk = max(1, min(rows, _RPTQ_CHUNK_VALUES // max(1, columns)))
    for start in range(0, rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, rows)
        signed = unpack_codes(
            result.codes[start:stop], stop - start, columns, result.bits
        )
        scale_cols = result.scales[start:stop].to(
            device=device, dtype=torch.float32
        )[:, cluster_of_column]
        zero_cols = result.zeros[start:stop].to(
            device=device, dtype=torch.float32
        )[:, cluster_of_column]
        decoded_perm = scale_cols * (signed.to(torch.float32) - zero_cols)
        original[start:stop, perm] = decoded_perm
    return original


class RPTQ:
    """Per-linear RPTQ task that captures channel ranges and the Hessian."""

    needs_module_output = False

    def __init__(self, module: nn.Module, qcfg: Optional[RPTQConfig] = None):
        self.qcfg = qcfg if qcfg is not None else RPTQConfig()
        if isinstance(module, NamedModule):
            self._named_module = module
            self.layer = module.module
            self.name = module.name
        else:
            self._named_module = None
            self.layer = module
            self.name = getattr(module, "name", module.__class__.__name__)
        if not isinstance(self.layer, (nn.Linear, Conv1D)):
            raise ValueError(
                "RPTQ supports only `nn.Linear` and `transformers.Conv1D` layers, got "
                f"`{self.layer.__class__.__name__}`."
            )
        weight = self.layer.weight
        if isinstance(self.layer, Conv1D):
            self.rows, self.columns = weight.shape[1], weight.shape[0]
        else:
            self.rows, self.columns = weight.shape[0], weight.shape[1]
        self.dev = weight.device
        self.nsamples = 0
        self.fwd_counter = 0
        self.lock = threading.Lock()
        self.H2: Optional[torch.Tensor] = None
        self._device_hessian_partials: Dict[torch.device, torch.Tensor] = {}
        self._device_sample_counts: Dict[torch.device, int] = {}
        self._channel_min: Optional[torch.Tensor] = None
        self._channel_max: Optional[torch.Tensor] = None
        self.fallback = getattr(self.qcfg, "fallback", None)
        self.fallback_used = False
        self.expected_nsamples: Optional[float] = None

    def free(self) -> None:
        self.H2 = None
        self._device_hessian_partials.clear()
        self._device_sample_counts.clear()
        self._channel_min = None
        self._channel_max = None

    def adopt_hessian_from(self, leader: "RPTQ") -> None:
        if leader is self:
            return
        if leader.columns != self.columns:
            raise ValueError(
                f"RPTQ: cannot share calibration statistics from `{leader.name}` "
                f"({leader.columns} columns) with `{self.name}` ({self.columns} columns)."
            )
        with leader.lock:
            source = leader._raw_hessian(self.dev)
            channel_min = (
                None
                if leader._channel_min is None
                else leader._channel_min.detach().to(self.dev, dtype=torch.float32, copy=True)
            )
            channel_max = (
                None
                if leader._channel_max is None
                else leader._channel_max.detach().to(self.dev, dtype=torch.float32, copy=True)
            )
            nsamples = leader.nsamples
            fwd_counter = leader.fwd_counter
            copy = safe_move_to(source.detach(), self.dev, dtype=torch.float32, copy=True)
        with self.lock:
            self.H2 = copy
            self.nsamples = nsamples
            self.fwd_counter = fwd_counter
            self._channel_min = channel_min
            self._channel_max = channel_max
            self._device_hessian_partials.clear()
            self._device_sample_counts.clear()

    @torch.no_grad()
    def add_batch(
        self,
        inp: torch.Tensor,
        out: Optional[torch.Tensor] = None,
        batch_index: Optional[int] = None,
        row_weights: Optional[torch.Tensor] = None,
    ) -> None:
        """Accumulate channel min/max and ``H = X^T X`` from calibration rows."""

        del out, batch_index
        if inp.dim() == 0:
            raise ValueError("RPTQ.add_batch expects an input with at least one dimension.")
        if inp.shape[-1] != self.columns:
            raise ValueError(
                f"RPTQ.add_batch expected {self.columns} input features, got {inp.shape[-1]}."
            )
        rows = inp.reshape(-1, self.columns)
        if rows.numel() == 0:
            return
        if not bool(torch.isfinite(rows).all()):
            raise ValueError("RPTQ calibration input contains non-finite values.")
        work_rows = rows.to(torch.float32)
        current_min = work_rows.amin(dim=0).to(device=self.dev, dtype=torch.float32)
        current_max = work_rows.amax(dim=0).to(device=self.dev, dtype=torch.float32)
        device = work_rows.device
        weighted = work_rows
        if row_weights is not None:
            weights = row_weights.reshape(-1).to(device=device, dtype=torch.float32)
            if weights.numel() != rows.shape[0]:
                raise ValueError(
                    f"RPTQ.add_batch row_weights has {weights.numel()} entries, "
                    f"expected {rows.shape[0]}."
                )
            if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
                raise ValueError("RPTQ.add_batch row_weights must be finite and non-negative.")
            weighted = work_rows * weights.sqrt().unsqueeze(1)
        inp_t = weighted.t()
        with self.lock:
            self.fwd_counter += 1
            if self._channel_min is None:
                self._channel_min = current_min
                self._channel_max = current_max
            else:
                self._channel_min = torch.minimum(self._channel_min, current_min)
                self._channel_max = torch.maximum(self._channel_max, current_max)
            partial = self._device_hessian_partials.get(device)
            if partial is None:
                partial = torch.zeros(
                    (self.columns, self.columns), dtype=torch.float32, device=device
                )
                self._device_hessian_partials[device] = partial
            with native_correction_precision(device):
                partial.addmm_(inp_t, inp_t.t(), beta=1.0, alpha=1.0)
            self._device_sample_counts[device] = (
                self._device_sample_counts.get(device, 0) + rows.shape[0]
            )
            self.nsamples += rows.shape[0]

    def _raw_hessian(self, target: torch.device) -> torch.Tensor:
        """Merge captured partials into the raw ``X^T X`` accumulator."""

        if self.H2 is not None:
            merged = safe_move_to(self.H2, target, dtype=torch.float32, copy=True)
        else:
            merged = torch.zeros(
                (self.columns, self.columns), dtype=torch.float32, device=target
            )
        for device in sorted(self._device_hessian_partials, key=_device_reduction_key):
            partial = self._device_hessian_partials[device]
            merged.add_(safe_move_to(partial, target, dtype=torch.float32))
        self.H2 = merged
        self._device_hessian_partials.clear()
        self._device_sample_counts.clear()
        return merged

    def _materialize_hessian(self, target: torch.device) -> torch.Tensor:
        raw = self._raw_hessian(target)
        if self.nsamples <= 0:
            return raw
        # Match the paper/author GPTQ normalization H = (2 / n) X^T X.
        return raw.mul(2.0 / float(self.nsamples))

    def materialize_hessian(self, target_device: Optional[torch.device] = None) -> torch.Tensor:
        target = torch.device(self.dev if target_device is None else target_device)
        with self.lock:
            return self._materialize_hessian(target)

    def _layer_weight(self) -> torch.Tensor:
        weight = self.layer.weight.data
        if isinstance(self.layer, Conv1D):
            weight = weight.t()
        return weight

    def _target_dtype(self) -> torch.dtype:
        dtype = self.layer.weight.data.dtype
        return dtype if dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32

    def _use_fallback(self) -> bool:
        return should_use_fallback(
            self.fallback, float(self.nsamples), self.expected_nsamples
        )

    @torch.no_grad()
    def quantize(self) -> tuple[RPTQQuantResult, float, float]:
        """Run RPTQ and return ``(result, duration_seconds, loss)``."""

        start = time.time()
        weight = self._layer_weight().to(self.dev)
        qcfg = self.qcfg
        zero_samples = self.nsamples == 0
        fallback_requested = zero_samples or self._use_fallback()
        self.fallback_used = fallback_requested
        if fallback_requested:
            log.warn(
                f"RPTQ: `{self.name}` observed {self.nsamples} calibration tokens; "
                "using RTN fallback for this projection."
            )
        if self._channel_min is None or self._channel_max is None:
            if not fallback_requested:
                raise ValueError(
                    f"RPTQ: `{self.name}` is missing calibration channel ranges."
                )
            # Without calibration rows, cluster from the weight column ranges
            # so the fallback stays finite and deterministic.
            channel_min = weight.amin(dim=0)
            channel_max = weight.amax(dim=0)
        else:
            channel_min = self._channel_min.to(self.dev)
            channel_max = self._channel_max.to(self.dev)
        hessian = None
        if not fallback_requested and str(qcfg.solver) == "gptq":
            hessian = self.materialize_hessian(self.dev)
        with native_correction_precision(self.dev):
            result = solve_rptq_weight(
                weight,
                hessian,
                channel_min,
                channel_max,
                bits=int(qcfg.bits),
                activation_bits=int(qcfg.activation_bits),
                activation_dynamic=bool(qcfg.activation_dynamic),
                clusters=int(qcfg.clusters),
                solver="rtn" if fallback_requested else str(qcfg.solver),
                hessian_mode=str(qcfg.hessian_mode),
                damping=float(qcfg.damp_percent),
                damp_auto_increment=float(qcfg.damp_auto_increment),
                blocksize=int(qcfg.blocksize),
                cluster_iters=int(qcfg.cluster_iters),
                cluster_seed=int(qcfg.cluster_seed),
                name=self.name,
                bias=getattr(self.layer, "bias", None) is not None,
            )
        result.stats["fallback"] = bool(fallback_requested)
        result.stats["nsamples"] = int(self.nsamples)
        result.quantized_weight = result.quantized_weight.to(self._target_dtype())
        duration = time.time() - start
        loss = math.sqrt(max(float(result.stats.get("projection", 0.0)), 0.0))
        if not math.isfinite(loss):
            raise ValueError(f"RPTQ: `{self.name}` produced a non-finite calibration loss.")
        result.stats["loss"] = loss
        result.stats["duration"] = duration
        return result, duration, loss


__all__ = [
    "ClusterPlan",
    "RPTQ",
    "RPTQQuantResult",
    "cluster_channels",
    "solve_rptq_weight",
    "unpack_weight_codes",
    "decode_result_weight",
]
