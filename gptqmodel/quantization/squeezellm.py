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
    if count == 1:
        return sorted_values[0]
    position = (count - 1) * float(q)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return (
        sorted_values[lower] * (1.0 - fraction)
        + sorted_values[upper] * fraction
    )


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
    sensitive_mask = torch.zeros(numel, dtype=torch.bool, device=device)
    if sensitivity_count > 0:
        _, indices = deterministic_topk(
            flat_fisher.unsqueeze(0),
            sensitivity_count,
            prefer_direct=True,
        )
        sensitive_mask[indices.reshape(-1)] = True

    remaining = ~sensitive_mask
    remaining_count = int(remaining.sum().item())
    magnitude_mask = torch.zeros(numel, dtype=torch.bool, device=device)

    if outlier_mode == "percent":
        magnitude_count = min(
            remaining_count,
            int(math.floor(numel * outlier_percent / 100.0)),
        )
        if magnitude_count > 0:
            candidates = flat_weight.abs().masked_fill(sensitive_mask, -float("inf"))
            _, indices = deterministic_topk(
                candidates.unsqueeze(0),
                magnitude_count,
                prefer_direct=True,
            )
            magnitude_mask[indices.reshape(-1)] = True
            magnitude_mask &= remaining
    else:
        sorted_weight, _ = torch.sort(flat_weight, stable=True)
        q1 = _quantile_sorted(sorted_weight, 0.25)
        q3 = _quantile_sorted(sorted_weight, 0.75)
        iqr = q3 - q1
        lower = q1 - float(outlier_iqr_range) * iqr
        upper = q3 + float(outlier_iqr_range) * iqr
        threshold = torch.maximum(lower.abs(), upper.abs())
        if bool(torch.isfinite(threshold)) and float(threshold) > 0.0:
            magnitude_mask = remaining & (flat_weight.abs() >= threshold)

    outlier_mask = (sensitive_mask | magnitude_mask).reshape(out_features, in_features)
    stats = {
        "sensitivity_count": int(sensitive_mask.sum().item()),
        "magnitude_count": int((magnitude_mask & remaining).sum().item()),
        "outlier_count": int(outlier_mask.sum().item()),
    }
    return outlier_mask, stats


def _assign_centers(weight: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """Nearest-center assignment with smallest-code tie breaking."""

    rows = weight.shape[0]
    codes = torch.zeros(
        (rows, weight.shape[1]), dtype=torch.int64, device=weight.device
    )
    best = (weight - centers[:, 0].unsqueeze(1)).square()
    for center_index in range(1, centers.shape[1]):
        distance = (weight - centers[:, center_index].unsqueeze(1)).square()
        # Strict comparison keeps the lower code index on exact ties.
        closer = distance < best
        best = torch.where(closer, distance, best)
        codes = torch.where(closer, center_index, codes)
    return codes


def _initial_centers(
    weight: torch.Tensor,
    valid: torch.Tensor,
    centers_count: int,
) -> torch.Tensor:
    """Deterministic equal-count quantile interval midpoints per row."""

    rows, columns = weight.shape
    sentinel = torch.full_like(weight, float("inf"))
    sortable = torch.where(valid, weight, sentinel)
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
    weights = torch.where(
        valid,
        torch.where(
            has_positive.unsqueeze(1),
            fisher,
            torch.ones_like(fisher),
        ),
        torch.zeros_like(fisher),
    )
    centers = _initial_centers(weight, valid, centers_count)
    codes = _assign_centers(weight, centers)
    codes = torch.where(valid, codes, torch.zeros_like(codes))

    iterations = 0
    for iteration in range(max_iters):
        iterations = iteration + 1
        sums = torch.zeros(
            (rows, centers_count), dtype=torch.float32, device=device
        )
        weighted_sums = torch.zeros_like(sums)
        weighted = weights * weight
        # Accumulate one cluster at a time so the reduction order is fixed on
        # every device (CUDA scatter_add atomic order is not deterministic).
        for center_index in range(centers_count):
            mask = codes == center_index
            sums[:, center_index] = torch.where(
                mask, weights, torch.zeros_like(weights)
            ).sum(dim=1)
            weighted_sums[:, center_index] = torch.where(
                mask, weighted, torch.zeros_like(weighted)
            ).sum(dim=1)
        populated = sums > 0.0
        safe_sums = torch.where(populated, sums, torch.ones_like(sums))
        updated = weighted_sums / safe_sums
        centers = torch.where(populated, updated, centers)

        new_codes = _assign_centers(weight, centers)
        new_codes = torch.where(valid, new_codes, torch.zeros_like(new_codes))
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
    codes = torch.where(valid, codes, torch.zeros_like(codes))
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
    weight_work = weight.to(dtype=work_dtype)
    fisher_work = fisher.to(dtype=work_dtype)
    centers_count = 1 << bits

    outlier_mask, outlier_stats = select_squeezellm_outliers(
        weight_work,
        fisher_work,
        sensitivity_percent=sensitivity_percent,
        outlier_mode=outlier_mode,
        outlier_percent=outlier_percent,
        outlier_iqr_range=outlier_iqr_range,
    )
    valid = ~outlier_mask

    centers = torch.zeros(
        (out_features, centers_count),
        dtype=work_dtype,
        device=weight.device,
    )
    codes = torch.zeros(
        (out_features, in_features),
        dtype=torch.int64,
        device=weight.device,
    )
    # ``_assign_centers`` keeps only one FP32 distance matrix per cluster, so a
    # larger row chunk bounds scratch at 16 MiB while amortizing Python loops.
    chunk = max(1, min(256, (1 << 22) // max(1, in_features)))
    total_iterations = 0
    for start in range(0, out_features, chunk):
        stop = min(start + chunk, out_features)
        chunk_centers, chunk_codes, iterations = _fit_rows(
            weight_work[start:stop],
            fisher_work[start:stop],
            valid[start:stop],
            centers_count=centers_count,
            max_iters=max_iters,
        )
        centers[start:stop] = chunk_centers
        codes[start:stop] = chunk_codes
        total_iterations = max(total_iterations, iterations)

    zero_indices = zero_center_indices(centers)
    codes = torch.where(
        outlier_mask,
        zero_indices.unsqueeze(1).expand_as(codes),
        codes,
    )

    center_zero = centers.gather(1, zero_indices.unsqueeze(1))
    residual = torch.where(
        outlier_mask,
        weight_work - center_zero,
        torch.zeros_like(weight_work),
    )
    sparse_mask = outlier_mask & (residual != 0)

    flat_mask = sparse_mask.reshape(-1)
    flat_indices = flat_mask.nonzero(as_tuple=False).reshape(-1)
    if flat_indices.numel() > 0:
        flat_indices = torch.sort(flat_indices, stable=True).values
    cols_flat = torch.remainder(flat_indices, in_features)
    residual_flat = residual.reshape(-1)
    vals = (
        residual_flat.gather(0, flat_indices)
        if flat_indices.numel() > 0
        else residual_flat[:0].clone()
    )
    counts = sparse_mask.sum(dim=1, dtype=torch.int64)
    row_offsets = torch.zeros(
        out_features + 1, dtype=torch.int64, device=weight.device
    )
    row_offsets[1:] = torch.cumsum(counts, dim=0)

    qweight = pack_codes(codes, bits)
    csr_rows = row_offsets.to(torch.int32)
    csr_cols = cols_flat.to(torch.int32)
    csr_vals = vals.to(torch.float32)
    nnz = int(csr_cols.numel())

    decoded = centers.gather(1, codes)
    if nnz > 0:
        decoded.view(-1).index_add_(0, flat_indices, csr_vals)

    squared_error = (decoded - weight_work).square()
    fisher_sum = fisher_work.sum()
    weighted_loss = (
        float((squared_error * fisher_work).sum() / fisher_sum)
        if float(fisher_sum) > 0.0
        else float(squared_error.mean())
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
        "mse": float(squared_error.mean()),
        "max_error": float(squared_error.max().sqrt()),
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
        weight_work = weight.to(torch.float32)
        fisher_work = self.fisher.to(device=weight_work.device, dtype=torch.float32)
        output_device = weight_work.device
        configured = getattr(self.qcfg, "device", None)
        if configured is not None and output_device.type == "cpu":
            try:
                target = as_torch_device(configured)
            except (TypeError, ValueError):
                target = None
            if target is not None and target.type == "cuda" and torch.cuda.is_available():
                weight_work = weight_work.to(device=target)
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
