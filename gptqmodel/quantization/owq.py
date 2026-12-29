# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OWQ (arXiv:2306.02272) clean-room Torch quantizer.

The solver chooses high-precision weak input columns from the calibration
Hessian and a trial row grid, then runs GPTQ-style feedback over the remaining
columns while the weak tail accumulates compensation. The persisted
``owq-v1`` payload stores low-bit codes, per-row scale/zero, weak indices and
the compensated weak weights.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch

from ..utils.deterministic_order import deterministic_topk
from ..utils.fallback import should_use_fallback
from ..utils.logger import setup_logger
from .config import OWQConfig
from .gptq import GPTQ
from .owq_codec import LAYOUT_ID, stored_bpw
from .quantizer import _neutralize_dead_columns


log = setup_logger()

_STORAGE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MIN_SUBNORMAL = {
    torch.float16: 2.0**-24,
    torch.bfloat16: 2.0**-133,
    torch.float32: 2.0**-149,
}
_BLOCK_SIZE = 128
_GRID_POWER = 2.4
_SCALE_FLOOR = 1e-8


@dataclass
class OWQQuantResult:
    """Packed payload produced by :class:`OWQ`."""

    codes: torch.Tensor
    scales: torch.Tensor
    zeros: torch.Tensor
    weak_indices: torch.Tensor
    weak_weight: torch.Tensor
    quantized_weight: Optional[torch.Tensor]
    in_features: int
    out_features: int
    bits: int
    weak_columns: int
    layout_version: str = LAYOUT_ID
    stats: Dict[str, Any] = field(default_factory=dict)


def _cast_scale_to_storage(scales: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Cast positive scales to the storage dtype and repair under/overflow."""

    if dtype not in _STORAGE_DTYPES:
        raise ValueError(f"OWQ storage dtype must be one of {_STORAGE_DTYPES}, got {dtype}.")
    finfo = torch.finfo(dtype)
    min_subnormal = _MIN_SUBNORMAL[dtype]
    cast = scales.to(dtype)
    repaired = torch.where(torch.isfinite(cast), cast, torch.full_like(cast, finfo.max))
    repaired = torch.where(repaired > 0, repaired, torch.full_like(repaired, min_subnormal))
    return repaired


def _storage_scale_float64(scales: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return _cast_scale_to_storage(scales, dtype).to(torch.float64)


def _candidate_scores(
    weights: torch.Tensor,
    candidates_t: torch.Tensor,
    candidates_z: torch.Tensor,
    radius: torch.Tensor,
    max_code: int,
    steps: int,
    storage_dtype: torch.dtype,
) -> torch.Tensor:
    """Return the mean ``|w - v|^2.4`` score for each candidate."""

    # weights: [B, C], radius: [B], candidates: [K]
    rows, columns = weights.shape
    scales = (
        radius.unsqueeze(1) * candidates_t.unsqueeze(0)
        / float(steps * max_code)
    ).clamp_min(_SCALE_FLOOR)
    scales = _storage_scale_float64(scales, storage_dtype)  # [B, K]
    zeros = candidates_z.to(torch.float64).unsqueeze(0)  # [1, K]
    lo = -zeros * scales
    hi = (float(max_code) - zeros) * scales
    clipped = weights.unsqueeze(1).clamp(lo.unsqueeze(2), hi.unsqueeze(2))
    codes = torch.round(clipped / scales.unsqueeze(2)) + zeros.unsqueeze(2)
    codes = codes.clamp_(0, max_code)
    values = (codes - zeros.unsqueeze(2)) * scales.unsqueeze(2)
    return (weights.unsqueeze(1) - values).abs().pow(_GRID_POWER).mean(dim=2)


@torch.inference_mode()
def fit_owq_row_grid(
    weights: torch.Tensor,
    bits: int,
    steps: int,
    storage_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit one asymmetric affine grid per output row.

    Returns ``(scales, zeros, codes, decoded)``. ``scales`` use the storage
    dtype, ``zeros`` are int64, ``codes`` are uint8 and ``decoded`` is float64.
    The search uses the paper's truncated-range enumeration with a storage
    rounded scale and a strict-improvement tie rule.
    """

    if not isinstance(weights, torch.Tensor) or weights.ndim != 2:
        raise ValueError("OWQ grid fitting requires a two-dimensional tensor.")
    if bits not in (3, 4):
        raise ValueError(f"OWQ bits must be 3 or 4, got {bits!r}.")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError(f"OWQ grid search steps must be positive, got {steps!r}.")
    if storage_dtype not in _STORAGE_DTYPES:
        raise ValueError(f"OWQ storage dtype must be one of {_STORAGE_DTYPES}.")
    rows, columns = int(weights.shape[0]), int(weights.shape[1])
    if rows <= 0 or columns <= 0:
        raise ValueError("OWQ grid fitting requires non-empty dimensions.")
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("OWQ grid fitting requires finite weights.")

    work = weights.detach().to(torch.float64)
    device = work.device
    max_code = (1 << bits) - 1
    upper = work.clamp_min(0.0).max(dim=1).values
    lower = work.clamp_max(0.0).min(dim=1).values
    radius = (upper - lower).clamp_min(0.0)
    all_zero = radius <= 0

    steps_values = torch.arange(1, steps + 1, device=device, dtype=torch.int64)
    zero_values = torch.arange(0, max_code + 1, device=device, dtype=torch.int64)
    grid_t, grid_z = torch.meshgrid(steps_values, zero_values, indexing="ij")
    candidate_t = grid_t.reshape(-1)
    candidate_z = grid_z.reshape(-1)
    candidate_count = int(candidate_t.numel())

    best_score = torch.full((rows,), float("inf"), dtype=torch.float64, device=device)
    best_t = torch.zeros((rows,), dtype=torch.int64, device=device)
    best_z = torch.zeros((rows,), dtype=torch.int64, device=device)

    # Bound the FP64 candidate score tile while keeping enough candidates in
    # flight to amortize kernel launches on accelerators.
    candidate_chunk = min(64, candidate_count)
    element_budget = 4 << 20
    row_chunk = max(
        1,
        min(
            rows,
            16,
            element_budget // max(1, columns * candidate_chunk),
        ),
    )
    for row_start in range(0, rows, row_chunk):
        row_stop = min(row_start + row_chunk, rows)
        row_weights = work[row_start:row_stop]
        row_radius = radius[row_start:row_stop]
        row_best = best_score[row_start:row_stop]
        row_best_t = best_t[row_start:row_stop]
        row_best_z = best_z[row_start:row_stop]
        for candidate_start in range(0, candidate_count, candidate_chunk):
            candidate_stop = min(candidate_start + candidate_chunk, candidate_count)
            scores = _candidate_scores(
                row_weights,
                candidate_t[candidate_start:candidate_stop],
                candidate_z[candidate_start:candidate_stop],
                row_radius,
                max_code,
                steps,
                storage_dtype,
            )
            scores_min = scores.amin(dim=1)
            positions = torch.arange(
                candidate_stop - candidate_start,
                dtype=torch.int64,
                device=device,
            )
            # Resolve equal candidate scores to the first enumeration entry
            # (lowest t, then lowest z) without a backend-dependent argmin.
            is_min = scores == scores_min.unsqueeze(1)
            local = torch.where(
                is_min,
                positions.unsqueeze(0),
                torch.full_like(scores, candidate_stop - candidate_start, dtype=torch.int64),
            ).amin(dim=1)
            chosen = candidate_start + local
            update = scores_min < row_best
            row_best = torch.where(update, scores_min, row_best)
            row_best_t = torch.where(update, candidate_t[chosen], row_best_t)
            row_best_z = torch.where(update, candidate_z[chosen], row_best_z)
        best_score[row_start:row_stop] = row_best
        best_t[row_start:row_stop] = row_best_t
        best_z[row_start:row_stop] = row_best_z

    # Recover the selected clipped interval, then force it to contain zero.
    selected_scale = (
        radius.unsqueeze(1) * best_t.unsqueeze(1).to(torch.float64)
        / float(steps * max_code)
    ).squeeze(1).clamp_min(_SCALE_FLOOR)
    selected_scale = _storage_scale_float64(selected_scale, storage_dtype)
    lo = -best_z.to(torch.float64) * selected_scale
    hi = (float(max_code) - best_z.to(torch.float64)) * selected_scale
    lo = torch.minimum(lo, torch.zeros_like(lo))
    hi = torch.maximum(hi, torch.zeros_like(hi))
    span = (hi - lo).clamp_min(0.0)
    scale = torch.where(all_zero, torch.ones_like(span), span / float(max_code))
    safe_scale = scale.clamp_min(_SCALE_FLOOR)
    zero_float = torch.round(-lo / safe_scale).clamp_(0, max_code)
    zero = torch.where(all_zero, torch.zeros_like(zero_float), zero_float).to(torch.int64)
    stored_scale = _cast_scale_to_storage(scale, storage_dtype)
    scale64 = stored_scale.to(torch.float64)

    codes = torch.round(work / scale64.unsqueeze(1)) + zero.to(torch.float64).unsqueeze(1)
    codes = codes.clamp_(0, max_code).to(torch.uint8)
    decoded = (codes.to(torch.float64) - zero.to(torch.float64).unsqueeze(1)) * scale64.unsqueeze(1)
    return stored_scale, zero, codes, decoded


def _validate_storage_weight_dtype(dtype: torch.dtype) -> None:
    if dtype not in _STORAGE_DTYPES:
        raise ValueError(
            f"OWQ requires float16, bfloat16, or float32 weights, got {dtype}."
        )


def _target_weak_columns(qcfg: OWQConfig, in_features: int, storage_dtype: torch.dtype) -> int:
    explicit = getattr(qcfg, "weak_columns", None)
    target = getattr(qcfg, "target_bpw", None)
    if explicit is not None and target is not None:
        raise ValueError("OWQConfig: specify exactly one of `weak_columns` or `target_bpw`.")
    if explicit is not None:
        count = int(explicit)
    elif target is not None:
        storage_bits = 8 * torch.empty(1, dtype=storage_dtype).element_size()
        count = int(round((float(target) - float(qcfg.bits)) * in_features / (storage_bits - float(qcfg.bits))))
    else:
        raise ValueError("OWQConfig: specify exactly one of `weak_columns` or `target_bpw`.")
    if count < 0 or count > in_features:
        raise ValueError(
            f"OWQ: weak column count {count} is outside [0, {in_features}]."
        )
    return count


class OWQ(GPTQ):
    """OWQ mixed-precision quantizer built on GPTQ Hessian capture."""

    def quantize(self, blocksize: int = _BLOCK_SIZE):
        del blocksize
        start = time.time()
        source_dtype = self.module.weight.dtype
        _validate_storage_weight_dtype(source_dtype)
        target_device = getattr(self.module, "target_device", None)
        if target_device is None:
            target_device = self.module.weight.device
        target_device = torch.device(target_device)

        bits = int(self.qcfg.bits)
        selection_steps = int(getattr(self.qcfg, "selection_steps", 40))
        search_steps = int(getattr(self.qcfg, "search_steps", 100))
        storage_bytes = torch.empty(1, dtype=source_dtype).element_size()
        weak_count = _target_weak_columns(self.qcfg, self.columns, source_dtype)

        fallback = self.nsamples == 0 or should_use_fallback(
            self.fallback, float(self.nsamples), self.expected_nsamples
        )
        if fallback:
            self._disable_shared_hessian_cache()
            weight = self.clone_module(device=target_device)
            if weak_count == 0:
                weak_indices = torch.empty(
                    (0,), dtype=torch.int32, device=target_device
                )
            elif weak_count == self.columns:
                weak_indices = torch.arange(
                    self.columns, dtype=torch.int32, device=target_device
                )
            else:
                # Without a usable calibration Hessian, retain the columns
                # with the largest weight energy as a deterministic proxy.
                column_energy = (weight.to(torch.float64) ** 2).sum(dim=0)
                _, selected = deterministic_topk(
                    column_energy.to(torch.float32),
                    weak_count,
                    largest=True,
                    prefer_direct=True,
                )
                weak_indices = torch.sort(selected, stable=True).values.to(
                    torch.int32
                )
            weak_mask = torch.zeros(
                self.columns, dtype=torch.bool, device=target_device
            )
            if weak_count:
                weak_mask[weak_indices.to(torch.long)] = True
            ordinary_indices = torch.arange(
                self.columns, dtype=torch.int64, device=target_device
            )[~weak_mask]
            ordinary_count = int(ordinary_indices.numel())
            if ordinary_count:
                scales, zeros, ordinary_codes, _ = fit_owq_row_grid(
                    weight[:, ordinary_indices],
                    bits,
                    search_steps,
                    source_dtype,
                )
            else:
                scales = torch.ones(
                    (self.rows,), dtype=source_dtype, device=target_device
                )
                zeros = torch.zeros(
                    (self.rows,), dtype=torch.int64, device=target_device
                )
                ordinary_codes = torch.empty(
                    (self.rows, 0), dtype=torch.uint8, device=target_device
                )
            codes = torch.zeros(
                (self.rows, self.columns),
                dtype=torch.uint8,
                device=target_device,
            )
            if ordinary_count:
                codes[:, ordinary_indices] = ordinary_codes
                codes[:, weak_indices.to(torch.long)] = zeros.to(
                    torch.uint8
                ).unsqueeze(1).expand(self.rows, weak_count)
            decoded = (
                codes.to(torch.float64) - zeros.to(torch.float64).unsqueeze(1)
            ) * scales.to(torch.float64).unsqueeze(1)
            weak_weight = (
                weight.index_select(1, weak_indices.to(torch.long))
                .to(source_dtype)
                .contiguous()
            )
            if weak_count:
                if not bool(torch.isfinite(weak_weight).all()):
                    raise ValueError(
                        "OWQ weak-column values overflow the storage dtype."
                    )
                decoded[:, weak_indices.to(torch.long)] = weak_weight.to(
                    torch.float64
                )
            quantized = decoded.to(source_dtype)
            avg_loss = float(
                ((quantized.to(torch.float64) - weight.to(torch.float64)) ** 2)
                .mean()
                .item()
            )
            result = OWQQuantResult(
                codes=codes,
                scales=scales,
                zeros=zeros,
                weak_indices=weak_indices.contiguous(),
                weak_weight=weak_weight,
                quantized_weight=quantized,
                in_features=self.columns,
                out_features=self.rows,
                bits=bits,
                weak_columns=weak_count,
                layout_version=LAYOUT_ID,
                stats={
                    "damp": 0.0,
                    "fallback": True,
                    "selection_steps": selection_steps,
                    "search_steps": search_steps,
                    "stored_bpw": stored_bpw(
                        self.rows,
                        self.columns,
                        bits,
                        weak_count,
                        storage_bytes,
                        bias_bytes=(
                            storage_bytes * self.rows
                            if getattr(self.module, "bias", None) is not None
                            else 0
                        ),
                    ),
                },
            )
            return result, time.time() - start, avg_loss

        hessian = self.finalize_hessian(target_device=target_device)
        self._release_deferred_hessian_sources()
        hessian = hessian.to(device=target_device)
        weight = self.clone_module(device=target_device)
        weight64 = weight.to(torch.float64)

        if weak_count == 0:
            weak_indices = torch.empty((0,), dtype=torch.int32, device=target_device)
        elif weak_count == self.columns:
            weak_indices = torch.arange(
                self.columns, dtype=torch.int32, device=target_device
            )
        else:
            trial_scales, trial_zeros, trial_codes, trial_decoded = fit_owq_row_grid(
                weight, bits, selection_steps, source_dtype
            )
            del trial_scales, trial_zeros, trial_codes
            column_error = (
                (weight64 - trial_decoded.to(device=target_device)) ** 2
            ).sum(dim=0)
            del trial_decoded
            scores = (
                torch.diagonal(hessian).to(torch.float64) * column_error
            ).to(torch.float32)
            # deterministic_topk resolves equal selection scores by original
            # column index on every device.
            _, selected = deterministic_topk(
                scores, weak_count, largest=True, prefer_direct=True
            )
            weak_indices = torch.sort(selected, stable=True).values.to(torch.int32)

        weak_mask = torch.zeros(self.columns, dtype=torch.bool, device=target_device)
        if weak_count:
            weak_mask[weak_indices.to(torch.long)] = True
        ordinary_indices = torch.arange(
            self.columns, dtype=torch.int64, device=target_device
        )[~weak_mask]
        permutation = torch.cat((ordinary_indices, weak_indices.to(torch.long)), dim=0)
        ordinary_count = int(ordinary_indices.numel())

        permuted_weight = weight64.index_select(1, permutation).contiguous()
        permuted_hessian = (
            hessian.index_select(0, permutation)
            .index_select(1, permutation)
            .to(torch.float64)
            .contiguous()
        )
        if ordinary_count:
            scales, zeros, ordinary_codes, _ = fit_owq_row_grid(
                permuted_weight[:, :ordinary_count], bits, search_steps, source_dtype
            )
            _neutralize_dead_columns(permuted_hessian, permuted_weight)
            hessian_inverse, damp = self.hessian_inverse(permuted_hessian)
            hessian_inverse = hessian_inverse.to(torch.float64)
            working = permuted_weight.clone()
            code_columns = ordinary_codes.clone()
            scale_f = scales.to(torch.float64).unsqueeze(1)
            zero_f = zeros.to(torch.float64).unsqueeze(1)
            max_code = (1 << bits) - 1

            for block_start in range(0, ordinary_count, _BLOCK_SIZE):
                block_stop = min(block_start + _BLOCK_SIZE, ordinary_count)
                errors = torch.empty(
                    (self.rows, block_stop - block_start),
                    dtype=torch.float64,
                    device=target_device,
                )
                for offset, column in enumerate(range(block_start, block_stop)):
                    values = working[:, column]
                    code = torch.round(values / scale_f[:, 0]) + zero_f[:, 0]
                    code = code.clamp_(0, max_code)
                    decoded = (code - zero_f[:, 0]) * scale_f[:, 0]
                    code_columns[:, column] = code.to(torch.uint8)
                    error = (values - decoded) / hessian_inverse[column, column]
                    errors[:, offset] = error
                    working[:, column] = decoded
                    if column + 1 < block_stop:
                        working[:, column + 1 : block_stop] -= (
                            error.unsqueeze(1)
                            * hessian_inverse[column, column + 1 : block_stop].unsqueeze(0)
                        )
                if block_stop < self.columns:
                    working[:, block_stop:] -= errors @ hessian_inverse[
                        block_start:block_stop, block_stop:
                    ]
            compensated_perm = working
            codes_perm = torch.zeros(
                (self.rows, self.columns), dtype=torch.uint8, device=target_device
            )
            codes_perm[:, :ordinary_count] = code_columns
            codes_perm[:, ordinary_count:] = zeros.to(torch.uint8).unsqueeze(1).expand(
                self.rows, self.columns - ordinary_count
            )
        else:
            scales = torch.ones((self.rows,), dtype=source_dtype, device=target_device)
            zeros = torch.zeros((self.rows,), dtype=torch.int64, device=target_device)
            damp = float(self.qcfg.damp_percent)
            compensated_perm = permuted_weight.clone()
            codes_perm = torch.zeros(
                (self.rows, self.columns), dtype=torch.uint8, device=target_device
            )

        # Scatter permuted coordinates back to original input-column order.
        codes_original = torch.empty_like(codes_perm)
        compensated_original = torch.empty_like(compensated_perm)
        codes_original[:, permutation] = codes_perm
        compensated_original[:, permutation] = compensated_perm

        weak_indices = torch.sort(weak_indices, stable=True).values
        weak_weight = compensated_original[:, weak_indices.to(torch.long)].to(source_dtype)
        if not bool(torch.isfinite(weak_weight).all()):
            raise ValueError("OWQ weak-column values overflow the storage dtype.")

        decoded_original = (
            codes_original.to(torch.float64) - zeros.to(torch.float64).unsqueeze(1)
        ) * scales.to(torch.float64).unsqueeze(1)
        if weak_count:
            decoded_original[:, weak_indices.to(torch.long)] = weak_weight.to(torch.float64)
        quantized_weight = decoded_original.to(source_dtype)
        avg_loss = float(
            ((quantized_weight.to(torch.float64) - weight.to(torch.float64)) ** 2)
            .mean()
            .item()
        )

        bias_bytes = (
            storage_bytes * self.rows
            if getattr(self.module, "bias", None) is not None
            else 0
        )
        result = OWQQuantResult(
            codes=codes_original,
            scales=scales,
            zeros=zeros,
            weak_indices=weak_indices.to(torch.int32).contiguous(),
            weak_weight=weak_weight.contiguous(),
            quantized_weight=quantized_weight,
            in_features=self.columns,
            out_features=self.rows,
            bits=bits,
            weak_columns=weak_count,
            layout_version=LAYOUT_ID,
            stats={
                "damp": float(damp),
                "fallback": False,
                "selection_steps": selection_steps,
                "search_steps": search_steps,
                "stored_bpw": stored_bpw(
                    self.rows,
                    self.columns,
                    bits,
                    weak_count,
                    storage_bytes,
                    bias_bytes=bias_bytes,
                ),
            },
        )
        self.H = None
        self._device_hessian_partials.clear()
        self._device_hessian_partial_ready.clear()
        return result, time.time() - start, avg_loss

    def free(self) -> None:
        super().free()
