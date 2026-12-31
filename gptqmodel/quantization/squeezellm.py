# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room SqueezeLLM quantizer (arXiv:2306.07629v4).

The implementation fits one non-uniform scalar codebook per output row with
Fisher-weighted k-means, removes Fisher-sensitive and magnitude outliers from
the dense fit, and stores the removed weights as FP32 CSR residuals relative to
the row's nearest-to-zero center.  No reference implementation code is used.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch

from gptqmodel_torch.conv1d import Conv1D

from ..utils.deterministic_order import deterministic_topk
from ..utils.logger import setup_logger
from ..utils.torch import as_torch_device
from .config import SqueezeLLMConfig
from .squeezellm_codec import (
    SQUEEZELLM_LAYOUT_VERSION,
    pack_codes,
    packed_words,
    padded_in_features,
    validate_bits,
    zero_center_indices,
)


log = setup_logger()


class SqueezeLLMConfigError(ValueError):
    """Explicit SqueezeLLM calibration or encoding error."""


@dataclass
class SqueezeLLMQuantResult:
    """Packed SqueezeLLM payload plus transient replay weight."""

    qweight: torch.Tensor
    codebook: torch.Tensor
    rows: torch.Tensor
    cols: torch.Tensor
    vals: torch.Tensor
    in_features: int
    out_features: int
    bits: int
    nnz: int
    quantized_weight: Optional[torch.Tensor] = None
    stats: Dict[str, Any] = field(default_factory=dict)


def _validate_finite_tensor(tensor: torch.Tensor, name: str) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise SqueezeLLMConfigError(f"SqueezeLLM {name} must be a torch.Tensor.")
    if not tensor.is_floating_point():
        raise SqueezeLLMConfigError(f"SqueezeLLM {name} must be floating point.")
    if not bool(torch.isfinite(tensor).all()):
        raise SqueezeLLMConfigError(f"SqueezeLLM {name} contains non-finite values.")


def _validate_percent(value, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
        or float(value) > 100.0
    ):
        raise SqueezeLLMConfigError(
            f"SqueezeLLM `{name}` must be a finite percentage in [0, 100], got {value!r}."
        )
    return float(value)


def _quantile_sorted(sorted_values: torch.Tensor, q: float) -> torch.Tensor:
    """Linear-interpolation quantile over an already sorted 1-D tensor."""

    count = sorted_values.numel()
    if count == 0:
        raise SqueezeLLMConfigError("SqueezeLLM cannot take a quantile of an empty tensor.")
    # Quantile interpolation is evaluated in FP32 even when the sorted source
    # is FP16/BF16, matching the solver's working precision.
    if count == 1:
        return sorted_values[0].to(torch.float32)
    position = (count - 1) * float(q)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return sorted_values[lower].to(torch.float32)
    fraction = position - lower
    lower_value = sorted_values[lower].to(torch.float32)
    upper_value = sorted_values[upper].to(torch.float32)
    return (
        lower_value * (1.0 - fraction)
        + upper_value * fraction
    )


def _select_topk_mask(
    values: torch.Tensor,
    count: int,
    exclude_mask: Optional[torch.Tensor],
    *,
    absolute: bool,
) -> torch.Tensor:
    """Return the exact stable top-``count`` mask over a flat tensor.

    Small selections are collected chunk by chunk, then merged in global
    position order so tie breaking still chooses the lowest flat index.  Large
    selections fall back to one full deterministic top-k call.
    """

    total = values.numel()
    excluded = int(exclude_mask.sum().item()) if exclude_mask is not None else 0
    eligible = total - excluded
    if count <= 0 or eligible <= 0:
        return torch.zeros(total, dtype=torch.bool, device=values.device)
    if count >= eligible:
        if exclude_mask is None:
            return torch.ones(total, dtype=torch.bool, device=values.device)
        return ~exclude_mask

    chunk_size = 1 << 20
    chunks = (total + chunk_size - 1) // chunk_size
    if chunks == 1 or count * chunks > max(1, total // 4):
        if absolute:
            candidates = values.abs()
        elif exclude_mask is None:
            candidates = values
        else:
            candidates = values.clone()
        if exclude_mask is not None:
            candidates = candidates.masked_fill(exclude_mask, -float("inf"))
        _, indices = deterministic_topk(
            candidates.unsqueeze(0),
            count,
            prefer_direct=True,
        )
        mask = torch.zeros(total, dtype=torch.bool, device=values.device)
        mask[indices.reshape(-1)] = True
        return mask

    candidate_values = []
    candidate_indices = []
    for start in range(0, total, chunk_size):
        stop = min(start + chunk_size, total)
        chunk = values[start:stop]
        if absolute:
            chunk_candidates = chunk.abs()
        elif exclude_mask is None:
            chunk_candidates = chunk
        else:
            chunk_candidates = chunk.clone()
        if exclude_mask is not None:
            chunk_candidates.masked_fill_(exclude_mask[start:stop], -float("inf"))
        local_count = min(count, stop - start)
        _, local_indices = deterministic_topk(
            chunk_candidates.unsqueeze(0),
            local_count,
            prefer_direct=True,
        )
        local_indices = torch.sort(
            local_indices.reshape(-1), stable=True
        ).values
        candidate_values.append(chunk_candidates.gather(0, local_indices))
        candidate_indices.append(local_indices + start)

    merged_values = torch.cat(candidate_values, dim=0)
    merged_indices = torch.cat(candidate_indices, dim=0)
    _, positions = deterministic_topk(
        merged_values.unsqueeze(0),
        count,
        prefer_direct=True,
    )
    selected = merged_indices[positions.reshape(-1)]
    mask = torch.zeros(total, dtype=torch.bool, device=values.device)
    mask[selected] = True
    return mask


def select_squeezellm_outliers(
    weight: torch.Tensor,
    fisher: torch.Tensor,
    *,
    sensitivity_percent: float,
    outlier_mode: str,
    outlier_percent: float,
    outlier_iqr_range: float,
) -> tuple[torch.Tensor, Dict[str, Any]]:
    """Return a boolean ``[out_features, in_features]`` outlier mask.

    Fisher-sensitive positions are selected first with a stable exact-count
    top-k.  Magnitude positions are selected only from the remaining positions:
    either as another exact-count top-k or with the reference-style symmetric
    IQR threshold.
    """

    if weight.ndim != 2 or fisher.shape != weight.shape:
        raise SqueezeLLMConfigError("SqueezeLLM weight and Fisher must share a 2-D shape.")
    if not torch.isfinite(fisher).all() or (fisher < 0).any():
        raise SqueezeLLMConfigError("SqueezeLLM Fisher weights must be finite and non-negative.")
    sensitivity_percent = _validate_percent(sensitivity_percent, "sensitivity_percent")
    outlier_percent = _validate_percent(outlier_percent, "outlier_percent")
    if outlier_mode not in ("percent", "iqr"):
        raise SqueezeLLMConfigError(
            f"SqueezeLLM outlier_mode must be 'percent' or 'iqr', got {outlier_mode!r}."
        )
    if (
        isinstance(outlier_iqr_range, bool)
        or not isinstance(outlier_iqr_range, (int, float))
        or not math.isfinite(float(outlier_iqr_range))
        or float(outlier_iqr_range) < 0.0
    ):
        raise SqueezeLLMConfigError(
            "SqueezeLLM outlier_iqr_range must be finite and non-negative."
        )

    out_features, in_features = weight.shape
    numel = out_features * in_features
    flat_weight = weight.reshape(-1)
    flat_fisher = fisher.reshape(-1)
    device = weight.device

    sensitivity_count = min(
        numel, int(math.floor(numel * sensitivity_percent / 100.0))
    )
    sensitive_mask = _select_topk_mask(
        flat_fisher, sensitivity_count, None, absolute=False
    )

    sensitivity_selected = int(sensitive_mask.sum().item())
    remaining_count = numel - sensitivity_selected

    if outlier_mode == "percent":
        magnitude_count = min(
            remaining_count,
            int(math.floor(numel * outlier_percent / 100.0)),
        )
        magnitude_mask = _select_topk_mask(
            flat_weight, magnitude_count, sensitive_mask, absolute=True
        )
    else:
        sorted_weight, _ = torch.sort(flat_weight, stable=True)
        q1 = _quantile_sorted(sorted_weight, 0.25)
        q3 = _quantile_sorted(sorted_weight, 0.75)
        iqr = q3 - q1
        lower = q1 - float(outlier_iqr_range) * iqr
        upper = q3 + float(outlier_iqr_range) * iqr
        threshold = torch.maximum(lower.abs(), upper.abs())
        magnitude_mask = torch.zeros(numel, dtype=torch.bool, device=device)
        if bool(torch.isfinite(threshold)) and float(threshold) > 0.0:
            # Compare in bounded flat chunks so no full-size FP32 abs plane is
            # materialized alongside the outlier masks.
            chunk_size = 1 << 20
            for start in range(0, numel, chunk_size):
                stop = min(start + chunk_size, numel)
                chunk = flat_weight[start:stop]
                if chunk.dtype != torch.float32:
                    chunk = chunk.to(torch.float32)
                chunk_mask = chunk.abs() >= threshold
                chunk_mask.masked_fill_(sensitive_mask[start:stop], False)
                magnitude_mask[start:stop] = chunk_mask

    sensitivity_mask_combined = sensitive_mask.logical_or_(magnitude_mask)
    outlier_mask = sensitivity_mask_combined.reshape(out_features, in_features)
    stats = {
        "sensitivity_count": sensitivity_selected,
        "magnitude_count": int(magnitude_mask.sum().item()),
        "outlier_count": int(outlier_mask.sum().item()),
    }
    return outlier_mask, stats


def _assign_centers(weight: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """Nearest-center assignment with smallest-code tie breaking."""

    rows = weight.shape[0]
    codes = torch.zeros(
        (rows, weight.shape[1]), dtype=torch.int64, device=weight.device
    )
    # Reuse two distance planes and one comparison mask for every center
    # instead of allocating fresh full-chunk temporaries per center.
    best = torch.empty_like(weight)
    distance = torch.empty_like(weight)
    closer = torch.empty(weight.shape, dtype=torch.bool, device=weight.device)
    torch.sub(weight, centers[:, 0].unsqueeze(1), out=best)
    best.square_()
    for center_index in range(1, centers.shape[1]):
        torch.sub(weight, centers[:, center_index].unsqueeze(1), out=distance)
        distance.square_()
        # Strict comparison keeps the lower code index on exact ties.
        torch.lt(distance, best, out=closer)
        codes.masked_fill_(closer, center_index)
        torch.minimum(best, distance, out=best)
    return codes


def _initial_centers(
    weight: torch.Tensor,
    valid: torch.Tensor,
    centers_count: int,
) -> torch.Tensor:
    """Deterministic equal-count quantile interval midpoints per row."""

    rows, columns = weight.shape
    sortable = torch.where(valid, weight, float("inf"))
    sorted_weight, _ = torch.sort(sortable, dim=1, stable=True)
    counts = valid.sum(dim=1)
    columns_per_center = []
    for center_index in range(centers_count):
        numerator = (2 * center_index + 1) * counts
        index = torch.div(
            numerator,
            2 * centers_count,
            rounding_mode="floor",
        )
        maximum = torch.clamp(counts - 1, min=0)
        index = torch.minimum(index, maximum)
        columns_per_center.append(sorted_weight.gather(1, index.unsqueeze(1)))
    centers = torch.cat(columns_per_center, dim=1)
    empty_rows = counts == 0
    if bool(empty_rows.any()):
        centers[empty_rows] = 0.0
    return centers


def _fit_rows(
    weight: torch.Tensor,
    fisher: torch.Tensor,
    valid: torch.Tensor,
    *,
    centers_count: int,
    max_iters: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Fit one chunk of output rows and return sorted centers and codes."""

    rows, columns = weight.shape
    device = weight.device
    has_positive = ((fisher > 0.0) & valid).any(dim=1)
    weights = torch.where(valid, fisher, 0.0)
    uniform_rows = ~has_positive
    if bool(uniform_rows.any()):
        weights[uniform_rows] = valid[uniform_rows].to(dtype=weights.dtype)
    centers = _initial_centers(weight, valid, centers_count)
    codes = _assign_centers(weight, centers)
    codes.masked_fill_(~valid, 0)

    weighted = weights * weight
    sums = torch.empty((rows, centers_count), dtype=torch.float32, device=device)
    weighted_sums = torch.empty_like(sums)
    masked = torch.empty_like(weights)
    not_cluster = torch.empty(codes.shape, dtype=torch.bool, device=device)
    iterations = 0
    for iteration in range(max_iters):
        iterations = iteration + 1
        sums.zero_()
        weighted_sums.zero_()
        # Accumulate one cluster at a time so the reduction order is fixed on
        # every device (CUDA scatter_add atomic order is not deterministic).
        for center_index in range(centers_count):
            torch.ne(codes, center_index, out=not_cluster)
            masked.copy_(weights)
            masked.masked_fill_(not_cluster, 0.0)
            sums[:, center_index] = masked.sum(dim=1)
            masked.copy_(weighted)
            masked.masked_fill_(not_cluster, 0.0)
            weighted_sums[:, center_index] = masked.sum(dim=1)
        populated = sums > 0.0
        safe_sums = torch.where(populated, sums, torch.ones_like(sums))
        updated = weighted_sums / safe_sums
        centers = torch.where(populated, updated, centers)

        new_codes = _assign_centers(weight, centers)
        new_codes.masked_fill_(~valid, 0)
        if torch.equal(new_codes, codes):
            codes = new_codes
            break
        codes = new_codes

    sorted_centers, order = torch.sort(centers, dim=1, stable=True)
    remap = torch.empty_like(order)
    positions = torch.arange(centers_count, device=device, dtype=order.dtype)
    remap.scatter_(1, order, positions.unsqueeze(0).expand(rows, centers_count))
    codes = remap.gather(1, codes)
    centers = sorted_centers
    # Recompute final labels against the stored centers with smallest-index ties.
    codes = _assign_centers(weight, centers)
    codes.masked_fill_(~valid, 0)
    return centers, codes, iterations


def fit_squeezellm_weight(
    weight: torch.Tensor,
    fisher: torch.Tensor,
    *,
    bits: int,
    sensitivity_percent: float = 0.05,
    outlier_mode: str = "percent",
    outlier_percent: float = 0.4,
    outlier_iqr_range: float = 1.5,
    max_iters: int = 50,
) -> SqueezeLLMQuantResult:
    """Quantize one logical ``[out_features, in_features]`` weight matrix."""

    bits = validate_bits(bits)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise SqueezeLLMConfigError(
            "SqueezeLLM weight must be a two-dimensional torch.Tensor."
        )
    if weight.numel() == 0:
        raise SqueezeLLMConfigError(
            "SqueezeLLM weight must be non-empty."
        )
    if not isinstance(fisher, torch.Tensor) or tuple(fisher.shape) != tuple(weight.shape):
        raise SqueezeLLMConfigError(
            f"SqueezeLLM Fisher must have shape {tuple(weight.shape)}."
        )
    if weight.device != fisher.device:
        raise SqueezeLLMConfigError("SqueezeLLM weight and Fisher must share a device.")
    if isinstance(max_iters, bool) or not isinstance(max_iters, int) or max_iters <= 0:
        raise SqueezeLLMConfigError("SqueezeLLM max_iters must be positive.")
    _validate_finite_tensor(weight, "weight")
    _validate_finite_tensor(fisher, "Fisher")
    if bool((fisher < 0).any()):
        raise SqueezeLLMConfigError("SqueezeLLM Fisher weights must be non-negative.")

    out_features, in_features = (int(weight.shape[0]), int(weight.shape[1]))
    work_dtype = torch.float32
    centers_count = 1 << bits

    # FP16/BF16 values widen to FP32 exactly, so selection can read them in
    # their stored dtype while every arithmetic step stays in FP32.  Wider
    # inputs (for example FP64) are narrowed once to preserve the FP32 solver
    # contract.
    exact_work_dtypes = (torch.float32, torch.float16, torch.bfloat16)
    weight_src = weight if weight.dtype in exact_work_dtypes else weight.to(dtype=work_dtype)
    fisher_src = fisher if fisher.dtype in exact_work_dtypes else fisher.to(dtype=work_dtype)

    outlier_mask, outlier_stats = select_squeezellm_outliers(
        weight_src,
        fisher_src,
        sensitivity_percent=sensitivity_percent,
        outlier_mode=outlier_mode,
        outlier_percent=outlier_percent,
        outlier_iqr_range=outlier_iqr_range,
    )

    centers = torch.empty(
        (out_features, centers_count),
        dtype=work_dtype,
        device=weight.device,
    )
    qweight = torch.empty(
        (packed_words(in_features, bits), out_features),
        dtype=torch.int32,
        device=weight.device,
    )
    decoded = torch.empty(
        (out_features, in_features), dtype=work_dtype, device=weight.device
    )
    counts = torch.zeros(out_features, dtype=torch.int64, device=weight.device)
    col_chunks = []
    val_chunks = []
    total_squared = torch.zeros((), dtype=torch.float32, device=weight.device)
    total_weighted = torch.zeros((), dtype=torch.float32, device=weight.device)
    total_fisher = torch.zeros((), dtype=torch.float32, device=weight.device)
    max_squared = torch.zeros((), dtype=torch.float32, device=weight.device)
    # ``_assign_centers`` keeps only one FP32 distance matrix per cluster, so a
    # larger row chunk bounds scratch at 16 MiB while amortizing Python loops.
    chunk = max(1, min(256, (1 << 22) // max(1, in_features)))
    total_iterations = 0
    for start in range(0, out_features, chunk):
        stop = min(start + chunk, out_features)
        weight_chunk = weight_src[start:stop]
        if weight_chunk.dtype != work_dtype:
            weight_chunk = weight_chunk.to(dtype=work_dtype)
        fisher_chunk = fisher_src[start:stop]
        if fisher_chunk.dtype != work_dtype:
            fisher_chunk = fisher_chunk.to(dtype=work_dtype)
        outlier_chunk = outlier_mask[start:stop]
        valid_chunk = ~outlier_chunk
        chunk_centers, chunk_codes, iterations = _fit_rows(
            weight_chunk,
            fisher_chunk,
            valid_chunk,
            centers_count=centers_count,
            max_iters=max_iters,
        )
        centers[start:stop] = chunk_centers
        zero_indices = zero_center_indices(chunk_centers)
        chunk_codes = torch.where(
            outlier_chunk,
            zero_indices.unsqueeze(1).expand_as(chunk_codes),
            chunk_codes,
        )
        qweight[:, start:stop] = pack_codes(chunk_codes, bits)

        chunk_decoded = chunk_centers.gather(1, chunk_codes)
        center_zero = chunk_centers.gather(
            1, zero_indices.unsqueeze(1)
        ).squeeze(1)
        flat_outliers = outlier_chunk.reshape(-1).nonzero(as_tuple=False).reshape(-1)
        if flat_outliers.numel() > 0:
            flat_outliers = torch.sort(flat_outliers, stable=True).values
            row_indices = torch.div(flat_outliers, in_features, rounding_mode="floor")
            col_indices = torch.remainder(flat_outliers, in_features)
            residual = (
                weight_chunk.reshape(-1).gather(0, flat_outliers)
                - center_zero.gather(0, row_indices)
            )
            keep = residual != 0
            if bool(keep.any()):
                flat_keep = flat_outliers[keep]
                col_keep = col_indices[keep]
                val_keep = residual[keep]
                chunk_decoded.reshape(-1).index_add_(0, flat_keep, val_keep)
                col_chunks.append(col_keep.to(torch.int32))
                val_chunks.append(val_keep.to(torch.float32))
                counts[start:stop] = torch.bincount(
                    row_indices[keep], minlength=stop - start
                )
        decoded[start:stop] = chunk_decoded

        squared_error = chunk_decoded - weight_chunk
        squared_error.square_()
        total_squared += squared_error.sum()
        max_squared = torch.maximum(max_squared, squared_error.max())
        squared_error.mul_(fisher_chunk)
        total_weighted += squared_error.sum()
        total_fisher += fisher_chunk.sum()
        total_iterations = max(total_iterations, iterations)

    row_offsets = torch.zeros(
        out_features + 1, dtype=torch.int64, device=weight.device
    )
    row_offsets[1:] = torch.cumsum(counts, dim=0)
    csr_rows = row_offsets.to(torch.int32)
    if col_chunks:
        csr_cols = torch.cat(col_chunks, dim=0)
        csr_vals = torch.cat(val_chunks, dim=0)
    else:
        csr_cols = torch.empty((0,), dtype=torch.int32, device=weight.device)
        csr_vals = torch.empty((0,), dtype=torch.float32, device=weight.device)
    nnz = int(csr_cols.numel())

    numel = out_features * in_features
    mse = float(total_squared / numel)
    max_error = float(max_squared.sqrt())
    fisher_sum = float(total_fisher)
    weighted_loss = (
        float(total_weighted / fisher_sum)
        if fisher_sum > 0.0
        else mse
    )
    stats = {
        "layout_version": SQUEEZELLM_LAYOUT_VERSION,
        "bits": bits,
        "outlier_mode": outlier_mode,
        "sensitivity_percent": float(sensitivity_percent),
        "outlier_percent": float(outlier_percent),
        "outlier_iqr_range": float(outlier_iqr_range),
        "max_iters": int(max_iters),
        "iterations": int(total_iterations),
        "nnz": nnz,
        "padded_in_features": padded_in_features(in_features),
        "mse": mse,
        "max_error": max_error,
        "weighted_loss": weighted_loss,
        **outlier_stats,
    }
    return SqueezeLLMQuantResult(
        qweight=qweight,
        codebook=centers,
        rows=csr_rows,
        cols=csr_cols,
        vals=csr_vals,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
        nnz=nnz,
        quantized_weight=decoded,
        stats=stats,
    )


class SqueezeLLM:
    """Per-module SqueezeLLM task used by the processor."""

    def __init__(
        self,
        module,
        qcfg: SqueezeLLMConfig,
        *,
        fisher: torch.Tensor,
        region_timer=None,
    ):
        if not isinstance(fisher, torch.Tensor):
            raise SqueezeLLMConfigError(
                "SqueezeLLM requires a precomputed Fisher diagonal."
            )
        self.module = module
        self.qcfg = qcfg
        self.fisher = fisher
        self.quant_result: Optional[SqueezeLLMQuantResult] = None
        self.nsamples = 1
        self.region_timer = region_timer

    @torch.inference_mode()
    def quantize(self):
        start = time.time()
        wrapped = self.module.module if hasattr(self.module, "module") else self.module
        weight = self.module.weight.data
        if isinstance(wrapped, Conv1D):
            weight = weight.t()
        weight_work = weight
        fisher_work = self.fisher.to(device=weight.device)
        output_device = weight.device
        configured = getattr(getattr(self.qcfg, "placement", None), "device", None)
        if configured is not None and output_device.type == "cpu":
            try:
                target = as_torch_device(configured)
            except (TypeError, ValueError):
                target = None
            if target is not None and target.type == "cuda" and torch.cuda.is_available():
                weight_work = weight.to(device=target)
                fisher_work = fisher_work.to(device=target)
        result = fit_squeezellm_weight(
            weight_work,
            fisher_work,
            bits=int(self.qcfg.bits),
            sensitivity_percent=float(self.qcfg.sensitivity_percent),
            outlier_mode=str(self.qcfg.outlier_mode),
            outlier_percent=float(self.qcfg.outlier_percent),
            outlier_iqr_range=float(self.qcfg.outlier_iqr_range),
            max_iters=int(self.qcfg.max_iters),
        )
        if result.qweight.device != output_device:
            result.qweight = result.qweight.to(device=output_device)
            result.codebook = result.codebook.to(device=output_device)
            result.rows = result.rows.to(device=output_device)
            result.cols = result.cols.to(device=output_device)
            result.vals = result.vals.to(device=output_device)
            if result.quantized_weight is not None:
                result.quantized_weight = result.quantized_weight.to(device=output_device)
        duration = time.time() - start
        result.stats["duration"] = duration
        result.stats["nsamples"] = 1
        self.quant_result = result
        return result, duration, float(result.stats["weighted_loss"])

    def free(self):
        self.fisher = None
        self.quant_result = None


__all__ = [
    "SqueezeLLMConfigError",
    "SqueezeLLMQuantResult",
    "SqueezeLLM",
    "fit_squeezellm_weight",
    "select_squeezellm_outliers",
]
