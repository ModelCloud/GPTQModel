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
_FIT_CANDIDATE_BUDGET = 4 << 20
_FIT_WORK_ELEMENTS = 1 << 20
_QUANTIZE_TILE_ELEMENTS = 1 << 20
_GATHER_TILE_ELEMENTS = 1 << 20
_HESSIAN_TILE_ELEMENTS = 1 << 20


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
    scale_limits: torch.Tensor,
) -> torch.Tensor:
    """Return the mean ``|w - v|^2.4`` score for each candidate."""

    # weights: [B, C], radius: [B], candidates: [K]
    scales = (radius.unsqueeze(1) * candidates_t.unsqueeze(0) / float(steps * max_code)).clamp_min(_SCALE_FLOOR)
    scales = _storage_scale_float64(scales, storage_dtype).clamp_max(scale_limits)
    zeros = candidates_z.to(torch.float64).unsqueeze(0)  # [1, K]
    lo = -zeros * scales
    hi = (float(max_code) - zeros) * scales
    # One FP64 [B, K, C] plane carries the clip, code, reconstruction and
    # residual in place.  Every elementwise step is the same op order as the
    # former four-plane expression, so the returned scores stay bit-identical.
    scores = weights.unsqueeze(1).clamp(lo.unsqueeze(2), hi.unsqueeze(2))
    scores.div_(scales.unsqueeze(2))
    scores.round_()
    scores.add_(zeros.unsqueeze(2))
    scores.clamp_(0, max_code)
    scores.sub_(zeros.unsqueeze(2))
    scores.mul_(scales.unsqueeze(2))
    scores.sub_(weights.unsqueeze(1))
    scores.abs_()
    scores.pow_(_GRID_POWER)
    return scores.mean(dim=2)


@torch.inference_mode()
def _fit_owq_row_grid(
    weights: torch.Tensor,
    bits: int,
    steps: int,
    storage_dtype: torch.dtype,
    *,
    need_codes: bool,
    need_decoded: bool,
    column_indices: Optional[torch.Tensor] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    if not isinstance(weights, torch.Tensor) or weights.ndim != 2:
        raise ValueError("OWQ grid fitting requires a two-dimensional tensor.")
    if bits not in (3, 4):
        raise ValueError(f"OWQ bits must be 3 or 4, got {bits!r}.")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError(f"OWQ grid search steps must be positive, got {steps!r}.")
    if storage_dtype not in _STORAGE_DTYPES:
        raise ValueError(f"OWQ storage dtype must be one of {_STORAGE_DTYPES}.")
    rows = int(weights.shape[0])
    if column_indices is None:
        columns = int(weights.shape[1])
    else:
        columns = int(column_indices.numel())
    if rows <= 0 or columns <= 0:
        raise ValueError("OWQ grid fitting requires non-empty dimensions.")

    device = weights.device
    max_code = (1 << bits) - 1

    steps_values = torch.arange(1, steps + 1, device=device, dtype=torch.int64)
    zero_values = torch.arange(0, max_code + 1, device=device, dtype=torch.int64)
    grid_t, grid_z = torch.meshgrid(steps_values, zero_values, indexing="ij")
    candidate_t = grid_t.reshape(-1)
    candidate_z = grid_z.reshape(-1)

    # Feedback can choose any code, including endpoints unused by the fit.
    # Round each endpoint's scale limit down to a representable stored scale.
    endpoint = torch.maximum(zero_values, max_code - zero_values)
    scale_limit = torch.finfo(storage_dtype).max / endpoint.to(torch.float64)
    rounded_limit = scale_limit.to(storage_dtype)
    scale_limits = torch.where(
        rounded_limit.to(torch.float64) > scale_limit,
        torch.nextafter(rounded_limit, torch.zeros_like(rounded_limit)),
        rounded_limit,
    ).to(torch.float64)
    candidate_count = int(candidate_t.numel())

    # Bound the FP64 candidate score tile while keeping enough candidates in
    # flight to amortize kernel launches on accelerators.
    candidate_chunk = min(64, candidate_count)
    row_chunk = max(
        1,
        min(
            rows,
            16,
            _FIT_CANDIDATE_BUDGET // max(1, columns * candidate_chunk),
        ),
    )
    stored_scales = torch.empty((rows,), dtype=storage_dtype, device=device)
    zeros_out = torch.empty((rows,), dtype=torch.int64, device=device)
    codes_out = torch.empty((rows, columns), dtype=torch.uint8, device=device) if need_codes else None
    decoded_out = torch.empty((rows, columns), dtype=torch.float64, device=device) if need_decoded else None

    work_chunk = max(
        row_chunk,
        min(rows, _FIT_WORK_ELEMENTS // max(1, columns)),
    )
    for work_start in range(0, rows, work_chunk):
        work_stop = min(work_start + work_chunk, rows)
        if column_indices is None:
            work = weights[work_start:work_stop].detach().to(torch.float64)
        else:
            work = weights[work_start:work_stop].detach().index_select(1, column_indices).to(torch.float64)
        if not bool(torch.isfinite(work).all()):
            raise ValueError("OWQ grid fitting requires finite weights.")

        work_upper = work.clamp_min(0.0).max(dim=1).values
        work_lower = work.clamp_max(0.0).min(dim=1).values
        radius_all = (work_upper - work_lower).clamp_min(0.0)
        work_rows = work_stop - work_start
        best_t_all = torch.zeros((work_rows,), dtype=torch.int64, device=device)
        best_z_all = torch.zeros((work_rows,), dtype=torch.int64, device=device)
        for row_start in range(work_start, work_stop, row_chunk):
            row_stop = min(row_start + row_chunk, work_stop)
            local_start = row_start - work_start
            local_stop = row_stop - work_start
            row_weights = work[local_start:local_stop]
            row_radius = radius_all[local_start:local_stop]
            row_best = torch.full(
                (row_stop - row_start,),
                float("inf"),
                dtype=torch.float64,
                device=device,
            )
            row_best_t = torch.zeros((row_stop - row_start,), dtype=torch.int64, device=device)
            row_best_z = torch.zeros((row_stop - row_start,), dtype=torch.int64, device=device)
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
                    scale_limits[candidate_z[candidate_start:candidate_stop]],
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
                    torch.full_like(
                        scores,
                        candidate_stop - candidate_start,
                        dtype=torch.int64,
                    ),
                ).amin(dim=1)
                chosen = candidate_start + local
                update = scores_min < row_best
                row_best = torch.where(update, scores_min, row_best)
                row_best_t = torch.where(update, candidate_t[chosen], row_best_t)
                row_best_z = torch.where(update, candidate_z[chosen], row_best_z)
            best_t_all[local_start:local_stop] = row_best_t
            best_z_all[local_start:local_stop] = row_best_z

        all_zero = radius_all <= 0
        selected_scale = (radius_all * best_t_all / float(steps * max_code)).clamp_min(_SCALE_FLOOR)
        scale64 = _storage_scale_float64(selected_scale, storage_dtype).clamp_max(scale_limits[best_z_all])
        scale64 = torch.where(all_zero, 1.0, scale64)
        zero = torch.where(all_zero, 0, best_z_all)
        stored_scale = scale64.to(storage_dtype)
        stored_scales[work_start:work_stop] = stored_scale
        zeros_out[work_start:work_stop] = zero

        if codes_out is not None or decoded_out is not None:
            codes = torch.round(work / scale64.unsqueeze(1)) + zero.to(torch.float64).unsqueeze(1)
            codes = codes.clamp_(0, max_code).to(torch.uint8)
            if codes_out is not None:
                codes_out[work_start:work_stop] = codes
            if decoded_out is not None:
                decoded = (codes.to(torch.float64) - zero.to(torch.float64).unsqueeze(1)) * scale64.unsqueeze(1)
                decoded_out[work_start:work_stop] = decoded
    return stored_scales, zeros_out, codes_out, decoded_out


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

    scales, zeros, codes, decoded = _fit_owq_row_grid(
        weights,
        bits,
        steps,
        storage_dtype,
        need_codes=True,
        need_decoded=True,
    )
    return scales, zeros, codes, decoded


def _gather_weight_float64(weight: torch.Tensor, permutation: torch.Tensor) -> torch.Tensor:
    """Gather permuted weight columns into FP64 in bounded column tiles."""

    rows = int(weight.shape[0])
    columns = int(permutation.numel())
    out = torch.empty((rows, columns), dtype=torch.float64, device=weight.device)
    tile_columns = max(1, _GATHER_TILE_ELEMENTS // max(1, rows))
    for start in range(0, columns, tile_columns):
        stop = min(start + tile_columns, columns)
        out[:, start:stop] = weight.index_select(1, permutation[start:stop]).to(torch.float64)
    return out


def _gather_hessian_float64(hessian: torch.Tensor, permutation: torch.Tensor) -> torch.Tensor:
    """Gather a permuted Hessian in bounded row tiles and widen once."""

    size = int(permutation.numel())
    out = torch.empty((size, size), dtype=torch.float64, device=hessian.device)
    tile_rows = max(1, _HESSIAN_TILE_ELEMENTS // max(1, size))
    for start in range(0, size, tile_rows):
        stop = min(start + tile_rows, size)
        block = hessian.index_select(0, permutation[start:stop])
        block = block.index_select(1, permutation)
        out[start:stop] = block.to(torch.float64)
    return out


def _quantized_weight_and_loss(
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    weak_indices: torch.Tensor,
    weak_weight: torch.Tensor,
    weight: torch.Tensor,
    source_dtype: torch.dtype,
) -> Tuple[torch.Tensor, float]:
    """Reconstruct the quantized weight and loss in bounded row tiles."""

    rows, columns = int(codes.shape[0]), int(codes.shape[1])
    out = torch.empty((rows, columns), dtype=source_dtype, device=codes.device)
    total_sq = torch.zeros((), dtype=torch.float64, device=codes.device)
    weak_columns = weak_indices.to(torch.long) if weak_indices.numel() else None
    tile_rows = max(1, _QUANTIZE_TILE_ELEMENTS // max(1, columns))
    for start in range(0, rows, tile_rows):
        stop = min(start + tile_rows, rows)
        zero = zeros[start:stop].to(torch.float64).unsqueeze(1)
        scale = scales[start:stop].to(torch.float64).unsqueeze(1)
        decoded = ((codes[start:stop].to(torch.float64) - zero) * scale).to(source_dtype)
        if weak_columns is not None:
            decoded[:, weak_columns] = weak_weight[start:stop]
        out[start:stop] = decoded
        diff = decoded.to(torch.float64) - weight[start:stop].to(torch.float64)
        diff.pow_(2)
        total_sq += diff.sum()
    return out, float((total_sq / (rows * columns)).item())


def _validate_storage_weight_dtype(dtype: torch.dtype) -> None:
    if dtype not in _STORAGE_DTYPES:
        raise ValueError(f"OWQ requires float16, bfloat16, or float32 weights, got {dtype}.")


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
        raise ValueError(f"OWQ: weak column count {count} is outside [0, {in_features}].")
    return count


def _select_weak_indices(scores: torch.Tensor, count: int) -> torch.Tensor:
    # Rank in FP64 so narrowing cannot turn distinct energies into ties.
    selected = torch.argsort(scores, descending=True, stable=True)[:count]
    return torch.sort(selected, stable=True).values.to(torch.int32)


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
        storage_bytes = self.module.weight.element_size()
        weak_count = _target_weak_columns(self.qcfg, self.columns, source_dtype)

        fallback = self.nsamples == 0 or should_use_fallback(
            self.fallback, float(self.nsamples), self.expected_nsamples
        )
        hessian = None
        if not fallback:
            hessian = self.finalize_hessian(target_device=target_device)
            self._release_deferred_hessian_sources()
            diagonal = hessian.diagonal()
            if not bool(torch.isfinite(diagonal).all()):
                raise ValueError("OWQ requires finite calibration Hessian values.")
            fallback = not bool((diagonal > 0).any())
        weight = self.clone_module(device=target_device)

        payload = None if fallback else self._calibrated_payload(weight, hessian, weak_count, source_dtype)
        if hessian is not None:
            hessian = None
            self.H = None
        fallback = payload is None
        if fallback:
            codes, scales, zeros, weak_indices, weak_weight = self._rtn_payload(weight, weak_count, source_dtype)
            damp = 0.0
        else:
            codes, scales, zeros, weak_indices, weak_weight, damp = payload

        if not bool(torch.isfinite(weak_weight).all()):
            raise ValueError("OWQ weak-column values overflow the storage dtype.")
        quantized_weight, avg_loss = _quantized_weight_and_loss(
            codes,
            scales,
            zeros,
            weak_indices,
            weak_weight,
            weight,
            source_dtype,
        )
        bias = getattr(self.module, "bias", None)
        result = OWQQuantResult(
            codes=codes,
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
                "fallback": fallback,
                "selection_steps": self.qcfg.selection_steps,
                "search_steps": self.qcfg.search_steps,
                "stored_bpw": stored_bpw(
                    self.rows,
                    self.columns,
                    bits,
                    weak_count,
                    storage_bytes,
                    bias_bytes=0 if bias is None else bias.numel() * bias.element_size(),
                ),
            },
        )
        self.H = None
        self._device_hessian_partials.clear()
        self._device_hessian_partial_ready.clear()
        return result, time.time() - start, avg_loss

    def _rtn_payload(self, weight, weak_count, source_dtype):
        self._disable_shared_hessian_cache()
        bits = int(self.qcfg.bits)
        target_device = weight.device
        if weak_count == 0:
            weak_indices = torch.empty((0,), dtype=torch.int32, device=target_device)
        elif weak_count == self.columns:
            weak_indices = torch.arange(self.columns, dtype=torch.int32, device=target_device)
        else:
            # Without a usable calibration Hessian, retain the columns
            # with the largest weight energy as a deterministic proxy.
            column_energy = weight.to(torch.float64, copy=True)
            column_energy.pow_(2)
            column_energy = column_energy.sum(dim=0)
            weak_indices = _select_weak_indices(column_energy, weak_count)
        weak_mask = torch.zeros(self.columns, dtype=torch.bool, device=target_device)
        if weak_count:
            weak_mask[weak_indices.to(torch.long)] = True
        ordinary_indices = torch.arange(self.columns, dtype=torch.int64, device=target_device)[~weak_mask]
        ordinary_count = int(ordinary_indices.numel())
        if ordinary_count:
            scales, zeros, ordinary_codes, _ = _fit_owq_row_grid(
                weight,
                bits,
                self.qcfg.search_steps,
                source_dtype,
                need_codes=True,
                need_decoded=False,
                column_indices=ordinary_indices,
            )
        else:
            scales = torch.ones((self.rows,), dtype=source_dtype, device=target_device)
            zeros = torch.zeros((self.rows,), dtype=torch.int64, device=target_device)
            ordinary_codes = torch.empty((self.rows, 0), dtype=torch.uint8, device=target_device)
        codes = torch.zeros(
            (self.rows, self.columns),
            dtype=torch.uint8,
            device=target_device,
        )
        if ordinary_count:
            codes[:, ordinary_indices] = ordinary_codes
            codes[:, weak_indices.to(torch.long)] = zeros.to(torch.uint8).unsqueeze(1).expand(self.rows, weak_count)
        weak_weight = weight.index_select(1, weak_indices.to(torch.long)).to(source_dtype)
        return codes, scales, zeros, weak_indices, weak_weight

    def _calibrated_payload(self, weight, hessian, weak_count, source_dtype):
        bits = int(self.qcfg.bits)
        selection_steps = int(self.qcfg.selection_steps)
        search_steps = int(self.qcfg.search_steps)
        target_device = weight.device
        hessian = hessian.to(device=target_device)

        if weak_count == 0:
            weak_indices = torch.empty((0,), dtype=torch.int32, device=target_device)
        elif weak_count == self.columns:
            weak_indices = torch.arange(self.columns, dtype=torch.int32, device=target_device)
        else:
            # Dead outliers must not set the trial range for live columns.
            trial_weight = weight.to(torch.float64, copy=True)
            trial_weight.masked_fill_(hessian.diagonal() == 0, 0)
            trial_scales, trial_zeros, _, trial_decoded = _fit_owq_row_grid(
                trial_weight,
                bits,
                selection_steps,
                source_dtype,
                need_codes=False,
                need_decoded=True,
            )
            del trial_scales, trial_zeros
            trial_weight.sub_(trial_decoded)
            del trial_decoded
            trial_weight.pow_(2)
            column_error = trial_weight.sum(dim=0)
            del trial_weight
            scores = torch.diagonal(hessian).to(torch.float64) * column_error
            weak_indices = _select_weak_indices(scores, weak_count)

        weak_mask = torch.zeros(self.columns, dtype=torch.bool, device=target_device)
        if weak_count:
            weak_mask[weak_indices.to(torch.long)] = True
        ordinary_indices = torch.arange(self.columns, dtype=torch.int64, device=target_device)[~weak_mask]
        permutation = torch.cat((ordinary_indices, weak_indices.to(torch.long)), dim=0)
        ordinary_count = int(ordinary_indices.numel())

        permuted_weight = _gather_weight_float64(weight, permutation)
        permuted_hessian = _gather_hessian_float64(hessian, permutation)
        if ordinary_count:
            _neutralize_dead_columns(permuted_hessian, permuted_weight)
            scales, zeros, _, _ = _fit_owq_row_grid(
                permuted_weight[:, :ordinary_count],
                bits,
                search_steps,
                source_dtype,
                need_codes=False,
                need_decoded=False,
            )
            hessian_inverse, damp = self.hessian_inverse(permuted_hessian)
            del permuted_hessian
            if hessian_inverse is None:
                return None
            working = permuted_weight
            code_columns = torch.empty((self.rows, ordinary_count), dtype=torch.uint8, device=target_device)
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
                        working[:, column + 1 : block_stop] -= error.unsqueeze(1) * hessian_inverse[
                            column, column + 1 : block_stop
                        ].unsqueeze(0)
                if block_stop < self.columns:
                    tail = working[:, block_stop:]
                    torch.addmm(
                        tail,
                        errors,
                        hessian_inverse[block_start:block_stop, block_stop:],
                        beta=1.0,
                        alpha=-1.0,
                        out=tail,
                    )
            compensated_perm = working
            codes_perm = torch.zeros((self.rows, self.columns), dtype=torch.uint8, device=target_device)
            codes_perm[:, :ordinary_count] = code_columns
            codes_perm[:, ordinary_count:] = (
                zeros.to(torch.uint8).unsqueeze(1).expand(self.rows, self.columns - ordinary_count)
            )
        else:
            scales = torch.ones((self.rows,), dtype=source_dtype, device=target_device)
            zeros = torch.zeros((self.rows,), dtype=torch.int64, device=target_device)
            damp = float(self.qcfg.damp_percent)
            compensated_perm = permuted_weight
            codes_perm = torch.zeros((self.rows, self.columns), dtype=torch.uint8, device=target_device)

        # Scatter permuted coordinates back to original input-column order.
        codes_original = torch.empty_like(codes_perm)
        codes_original[:, permutation] = codes_perm
        del codes_perm

        weak_weight = compensated_perm[:, ordinary_count:].to(source_dtype)
        del compensated_perm
        return codes_original, scales, zeros, weak_indices, weak_weight, damp
