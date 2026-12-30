# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room SpQR two-level sparse quantizer.

SpQR combines a GPTQ-style sequential error-feedback solve with a two-level
3-bit affine grid and a sparse FP16 exception table.  This implementation is
written from the paper's equations and the public algorithmic description; it
does not use the reference implementation's source.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch

from ..utils.logger import setup_logger
from .gptq import GPTQ, recover_damped_hessian_factor
from .spqr_codec import (
    SPQR_BITS,
    SPQR_GROUP_SIZE,
    SPQR_LAYOUT_VERSION,
    SPQR_MAX_CODE,
    SPQR_ROW_GROUP_SIZE,
    pack_codes,
    pack_group_codes,
    spqr_group_count,
    spqr_payload_bytes,
    spqr_row_group_count,
)


log = setup_logger()

__all__ = ["SpQR", "SpQRQuantResult", "fit_spqr_weight"]


@dataclass
class SpQRQuantResult:
    """Packed SpQR payload plus the transient calibration replay weight."""

    qweight: torch.Tensor
    group_codes: torch.Tensor
    ss: torch.Tensor
    zs: torch.Tensor
    sz: torch.Tensor
    zz: torch.Tensor
    rows: torch.Tensor
    cols: torch.Tensor
    vals: torch.Tensor
    quantized_weight: Optional[torch.Tensor]
    in_features: int
    out_features: int
    bits: int
    group_size: int
    row_group_size: int
    layout_version: str
    stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def nnz(self) -> int:
        return int(self.cols.numel())


def _validate_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"SpQR {name} must be a positive integer, got {value!r}.")
    return int(value)


def _validate_threshold(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"SpQR outlier_relative_threshold must be a non-negative number or inf, got {value!r}."
        )
    value = float(value)
    if math.isnan(value) or value < 0.0:
        raise ValueError(
            f"SpQR outlier_relative_threshold must be non-negative and not NaN, got {value!r}."
        )
    return value


def _fit_first_level(
    values: torch.Tensor, valid: Optional[torch.Tensor] = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit one asymmetric 3-bit affine grid per row.

    Constant rows are represented exactly: zero uses scale 1 / zero 0, a
    positive constant uses scale ``c`` / zero 0, and a negative constant uses
    scale ``|c|`` / zero 1.  This avoids the reference implementation's
    constant-group bias toward zero.
    """

    rows, columns = int(values.shape[0]), int(values.shape[1])
    if valid is None:
        valid = torch.ones((rows, columns), dtype=torch.bool, device=values.device)
    has_any = valid.any(dim=1)
    big = torch.finfo(values.dtype).max
    minimum = torch.where(valid, values, big).amin(dim=1)
    maximum = torch.where(valid, values, -big).amax(dim=1)
    no_valid = ~has_any
    if bool(no_valid.any()):
        minimum = torch.where(no_valid, torch.zeros_like(minimum), minimum)
        maximum = torch.where(no_valid, torch.zeros_like(maximum), maximum)
    span = maximum - minimum
    is_constant = span == 0
    safe_span = torch.where(is_constant, torch.ones_like(span), span)
    scale = safe_span / 7.0
    zero = -minimum / scale

    constant_scale = torch.where(minimum != 0, minimum.abs(), torch.ones_like(minimum))
    constant_zero = torch.where(
        minimum > 0, torch.zeros_like(minimum), torch.where(
            minimum < 0, torch.ones_like(minimum), torch.zeros_like(minimum)
        )
    )
    scale = torch.where(is_constant, constant_scale, scale)
    zero = torch.where(is_constant, constant_zero, zero)
    if not bool(torch.isfinite(scale).all()) or not bool(torch.isfinite(zero).all()):
        raise ValueError("SpQR affine grid parameters are not finite.")
    if bool((scale <= 0).any()):
        raise ValueError("SpQR affine grid scale underflowed to zero.")
    return scale.to(torch.float32), zero.to(torch.float32)


def _encode_affine(
    values: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    codes = torch.round(values / scale + zero).clamp_(0, SPQR_MAX_CODE)
    decoded = scale * (codes - zero)
    return codes, decoded


def _first_level_errors(
    values: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    inv_diag: torch.Tensor,
) -> torch.Tensor:
    codes, decoded = _encode_affine(
        values, scale.unsqueeze(1), zero.unsqueeze(1)
    )
    del codes
    error = (values - decoded) / inv_diag
    return error.square().sum(dim=1)


def _loo_outlier_mask(
    group_values: torch.Tensor,
    inv_diag: torch.Tensor,
    threshold: float,
) -> torch.Tensor:
    """Per-element leave-one-out pre-screen for a 16-column group."""

    rows, columns = int(group_values.shape[0]), int(group_values.shape[1])
    scale, zero = _fit_first_level(group_values)
    baseline = _first_level_errors(group_values, scale, zero, inv_diag)
    leave_one_out = torch.empty((rows, columns), dtype=torch.float32, device=group_values.device)
    if columns <= 1:
        # Leaving out the only column leaves an empty group whose error is 0.
        leave_one_out.zero_()
    else:
        all_columns = torch.arange(columns, device=group_values.device)
        for dropped in range(columns):
            keep = all_columns != dropped
            subset = group_values[:, keep]
            sub_scale, sub_zero = _fit_first_level(subset)
            sub_error = _first_level_errors(
                subset, sub_scale, sub_zero, inv_diag[keep]
            )
            leave_one_out[:, dropped] = sub_error
    improvement = baseline.unsqueeze(1) - leave_one_out
    return improvement > threshold


def _fit_second_level_pair(
    scale_values: torch.Tensor,
    zero_values: torch.Tensor,
    row_group_size: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Fit independent second-level grids for first-level scale and zero."""

    rows = int(scale_values.shape[0])
    row_groups = (rows + row_group_size - 1) // row_group_size
    ss = torch.empty((row_groups,), dtype=torch.float16, device=scale_values.device)
    zs = torch.empty_like(ss)
    sz = torch.empty((row_groups,), dtype=torch.float16, device=scale_values.device)
    zz = torch.empty((row_groups,), dtype=torch.float16, device=scale_values.device)
    s_hat = torch.empty_like(scale_values)
    z_hat = torch.empty_like(zero_values)
    for rg in range(row_groups):
        start = rg * row_group_size
        stop = min(start + row_group_size, rows)
        for values, scale_out, zero_out, decoded_out in (
            (scale_values, ss, zs, s_hat),
            (zero_values, sz, zz, z_hat),
        ):
            block = values[start:stop].reshape(1, -1)
            scale, zero = _fit_first_level(block)
            scale16 = scale.to(torch.float16)
            zero16 = zero.to(torch.float16)
            if not bool(torch.isfinite(scale16).all()) or not bool(torch.isfinite(zero16).all()):
                raise ValueError("SpQR second-level FP16 parameters overflow.")
            if bool((scale16 <= 0).any()):
                raise ValueError("SpQR second-level scale underflowed to zero in FP16.")
            scale_out[rg] = scale16[0]
            zero_out[rg] = zero16[0]
            _, dec = _encode_affine(
                block, scale16[0].to(torch.float32), zero16[0].to(torch.float32)
            )
            decoded_out[start:stop] = dec.reshape(-1)
    if not bool(torch.isfinite(s_hat).all()) or not bool(torch.isfinite(z_hat).all()):
        raise ValueError("SpQR second-level grid produced non-finite first-level parameters.")
    if bool((s_hat <= 0).any()):
        raise ValueError("SpQR second-level grid underflowed a first-level scale.")
    return ss, zs, sz, zz, s_hat, z_hat


def _second_level_codes(
    first_level: torch.Tensor,
    row_group_size: int,
    stored_scale: torch.Tensor,
    stored_zero: torch.Tensor,
) -> torch.Tensor:
    rows = int(first_level.shape[0])
    codes = torch.empty_like(first_level, dtype=torch.int64)
    for rg in range(int(stored_scale.numel())):
        start = rg * row_group_size
        stop = min(start + row_group_size, rows)
        block = first_level[start:stop].reshape(1, -1)
        q, _ = _encode_affine(
            block,
            stored_scale[rg].to(torch.float32),
            stored_zero[rg].to(torch.float32),
        )
        codes[start:stop] = q.reshape(-1)
    return codes


def fit_spqr_weight(
    weight: torch.Tensor,
    hessian: Optional[torch.Tensor] = None,
    *,
    bits: int = SPQR_BITS,
    group_size: int = SPQR_GROUP_SIZE,
    row_group_size: int = SPQR_ROW_GROUP_SIZE,
    outlier_relative_threshold: float = 0.2,
    simplified_outliers: bool = False,
    damp_percent: float = 0.01,
    damp_auto_increment: float = 0.0,
    layout_version: str = SPQR_LAYOUT_VERSION,
) -> SpQRQuantResult:
    """Quantize one ``[out_features, in_features]`` matrix into SpQR v1."""

    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError("SpQR weight must be a two-dimensional torch.Tensor.")
    if not weight.is_floating_point():
        raise ValueError("SpQR weight must be floating point.")
    if weight.numel() == 0:
        raise ValueError("SpQR weight must be non-empty.")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("SpQR weight must contain only finite values.")
    bits = _validate_positive_int(bits, "bits")
    if bits != SPQR_BITS:
        raise ValueError(f"SpQR v1 supports {SPQR_BITS}-bit codes only, got {bits}.")
    group_size = _validate_positive_int(group_size, "group_size")
    row_group_size = _validate_positive_int(row_group_size, "row_group_size")
    threshold = _validate_threshold(outlier_relative_threshold)
    if not isinstance(simplified_outliers, bool):
        raise TypeError("SpQR simplified_outliers must be a bool.")
    if layout_version != SPQR_LAYOUT_VERSION:
        raise ValueError(
            f"SpQR layout_version must be {SPQR_LAYOUT_VERSION!r}, got {layout_version!r}."
        )
    if isinstance(damp_percent, bool) or not isinstance(damp_percent, (int, float)):
        raise ValueError("SpQR damp_percent must be numeric.")
    if damp_percent < 0.0 or not math.isfinite(float(damp_percent)):
        raise ValueError("SpQR damp_percent must be finite and non-negative.")
    if isinstance(damp_auto_increment, bool) or not isinstance(damp_auto_increment, (int, float)):
        raise ValueError("SpQR damp_auto_increment must be numeric.")
    if damp_auto_increment < 0.0 or not math.isfinite(float(damp_auto_increment)):
        raise ValueError("SpQR damp_auto_increment must be finite and non-negative.")

    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    device = weight.device
    source_dtype = weight.dtype
    work = weight.detach().to(device=device, dtype=torch.float32, copy=True)
    groups = spqr_group_count(in_features, group_size)
    row_groups = spqr_row_group_count(out_features, row_group_size)

    hessian_factor = None
    damp_used = float(damp_percent)
    fallback = False
    if hessian is not None:
        if not isinstance(hessian, torch.Tensor) or hessian.shape != (in_features, in_features):
            raise ValueError(
                f"SpQR hessian must have shape {(in_features, in_features)}, "
                f"got {tuple(hessian.shape) if isinstance(hessian, torch.Tensor) else type(hessian)}."
            )
        if not bool(torch.isfinite(hessian).all()):
            raise ValueError("SpQR hessian must contain only finite values.")
        hessian_work = hessian.detach().to(device=device, dtype=torch.float32, copy=True)
        diag = hessian_work.diagonal()
        dead = diag == 0
        if bool(dead.any()):
            work[:, dead] = 0.0
            hessian_work[dead, dead] = 1.0
        if bool((hessian_work.diagonal() > 0).any()):
            factor, used = recover_damped_hessian_factor(
                hessian_work,
                damp_percent=float(damp_percent),
                damp_auto_increment=float(damp_auto_increment),
                name="spqr",
            )
            if factor is not None and bool(torch.isfinite(factor).all()):
                hessian_factor = factor
                damp_used = float(used)
            else:
                fallback = True
        else:
            fallback = True
        del hessian_work

    if hessian_factor is not None:
        inverse_diag = torch.diagonal(hessian_factor).to(torch.float32)
        if bool((inverse_diag <= 0).any()) or not bool(torch.isfinite(inverse_diag).all()):
            hessian_factor = None
            inverse_diag = torch.ones((in_features,), dtype=torch.float32, device=device)
            fallback = True
    else:
        inverse_diag = torch.ones((in_features,), dtype=torch.float32, device=device)

    if threshold == float("inf"):
        tau = float("inf")
        use_outliers = False
    else:
        variance = work.var(dim=0, correction=0)
        scale_factor = (variance / inverse_diag.square()).mean()
        if not bool(torch.isfinite(scale_factor)) or float(scale_factor) <= 0.0:
            # Identical or single-row weights have zero cross-row variance.
            # Fall back to column magnitude so a finite threshold does not
            # turn every nonzero quantization error into an outlier.
            scale_factor = (work.square().mean(dim=0) / inverse_diag.square()).mean()
        tau = float(threshold * float(scale_factor.item())) if bool(torch.isfinite(scale_factor)) else 0.0
        use_outliers = True

    q_codes = torch.zeros((out_features, in_features), dtype=torch.int64, device=device)
    s_codes = torch.zeros((out_features, groups), dtype=torch.int64, device=device)
    z_codes = torch.zeros((out_features, groups), dtype=torch.int64, device=device)
    ss = torch.ones((row_groups, groups), dtype=torch.float16, device=device)
    zs = torch.zeros_like(ss)
    sz = torch.ones_like(ss)
    zz = torch.zeros_like(ss)
    decoded_weight = torch.empty((out_features, in_features), dtype=torch.float32, device=device)

    outlier_rows: list[torch.Tensor] = []
    outlier_cols: list[torch.Tensor] = []
    outlier_vals: list[torch.Tensor] = []

    for group_index in range(groups):
        start = group_index * group_size
        stop = min(start + group_size, in_features)
        width = stop - start
        group_values = work[:, start:stop]
        group_inv = inverse_diag[start:stop]

        candidate = torch.zeros((out_features, width), dtype=torch.bool, device=device)
        if use_outliers and not simplified_outliers:
            candidate = _loo_outlier_mask(group_values, group_inv, tau)
        valid = ~candidate if bool(candidate.any()) else None
        scale, zero = _fit_first_level(group_values, valid)
        ss_col, zs_col, sz_col, zz_col, s_hat, z_hat = _fit_second_level_pair(
            scale, zero, row_group_size
        )
        ss[:, group_index] = ss_col
        zs[:, group_index] = zs_col
        sz[:, group_index] = sz_col
        zz[:, group_index] = zz_col
        s_code_col = _second_level_codes(scale, row_group_size, ss_col, zs_col)
        z_code_col = _second_level_codes(zero, row_group_size, sz_col, zz_col)
        s_codes[:, group_index] = s_code_col
        z_codes[:, group_index] = z_code_col

        group_errors = torch.zeros((out_features, width), dtype=torch.float32, device=device)
        for offset in range(width):
            column = start + offset
            values = work[:, column]
            code, decoded = _encode_affine(values, s_hat, z_hat)
            delta = values - decoded
            error = delta / inverse_diag[column]
            if use_outliers:
                is_outlier = error.square() > tau
                if bool(is_outlier.any()):
                    stored_outliers = values[is_outlier].to(torch.float16)
                    if not bool(torch.isfinite(stored_outliers).all()):
                        raise ValueError("SpQR sparse outlier values overflow FP16.")
                    if bool(
                        ((values[is_outlier] != 0) & (stored_outliers == 0)).any()
                    ):
                        raise ValueError("SpQR sparse outlier values underflow FP16.")
                    rounded_outliers = torch.zeros_like(values)
                    rounded_outliers[is_outlier] = stored_outliers.to(dtype=torch.float32)
                    code = torch.where(is_outlier, torch.zeros_like(code), code)
                    decoded = torch.where(is_outlier, rounded_outliers, decoded)
                    error = torch.where(is_outlier, torch.zeros_like(error), error)
                    outlier_rows.append(
                        torch.nonzero(is_outlier, as_tuple=False).flatten().to(torch.int32)
                    )
                    outlier_cols.append(
                        torch.full(
                            (int(is_outlier.sum().item()),),
                            column,
                            dtype=torch.int32,
                            device=device,
                        )
                    )
                    outlier_vals.append(stored_outliers)
            q_codes[:, column] = code
            decoded_weight[:, column] = decoded
            group_errors[:, offset] = error
            if hessian_factor is not None and offset + 1 < width:
                next_stop = stop
                if column + 1 < next_stop:
                    work[:, column + 1 : next_stop] -= (
                        error.unsqueeze(1) * hessian_factor[column, column + 1 : next_stop].unsqueeze(0)
                    )
        if hessian_factor is not None and stop < in_features:
            tail_update = group_errors @ hessian_factor[start:stop, stop:]
            work[:, stop:] -= tail_update
            del tail_update
        del group_errors, group_values, scale, zero, s_hat, z_hat

    if not bool(torch.isfinite(decoded_weight).all()):
        raise ValueError("SpQR quantization produced non-finite decoded weights.")

    # Convert sparse entries to FP16 and sort deterministically by (row, column).
    if outlier_rows:
        rows_flat = torch.cat(outlier_rows, dim=0)
        cols_flat = torch.cat(outlier_cols, dim=0)
        vals16 = torch.cat(outlier_vals, dim=0)
        if not bool(torch.isfinite(vals16).all()):
            raise ValueError("SpQR sparse outlier values overflow FP16.")
        order_key = rows_flat.to(torch.int64) * in_features + cols_flat.to(torch.int64)
        order = torch.argsort(order_key, stable=True)
        rows_flat = rows_flat[order].to(torch.int32)
        cols_flat = cols_flat[order].to(torch.int32)
        vals16 = vals16[order]
        counts = torch.bincount(rows_flat.to(torch.int64), minlength=out_features)
        csr_rows = torch.zeros((out_features + 1,), dtype=torch.int32, device=device)
        csr_rows[1:] = torch.cumsum(counts, dim=0).to(torch.int32)
        csr_cols = cols_flat
        csr_vals = vals16
        del rows_flat, cols_flat, order_key, order, counts
    else:
        csr_rows = torch.zeros((out_features + 1,), dtype=torch.int32, device=device)
        csr_cols = torch.empty((0,), dtype=torch.int32, device=device)
        csr_vals = torch.empty((0,), dtype=torch.float16, device=device)

    qweight = pack_codes(q_codes, bits=bits)
    group_codes = pack_group_codes(s_codes, z_codes)
    nnz = int(csr_cols.numel())
    decoded_cpu = decoded_weight.to(source_dtype)
    if not bool(torch.isfinite(decoded_cpu).all()):
        raise ValueError(
            f"SpQR decoded weights overflow the source dtype {source_dtype}."
        )
    mse_sum = torch.zeros((), dtype=torch.float64, device=device)
    chunk_rows = max(1, (1 << 20) // max(1, in_features))
    for row_start in range(0, out_features, chunk_rows):
        row_stop = min(row_start + chunk_rows, out_features)
        delta = (
            decoded_cpu[row_start:row_stop].to(torch.float64)
            - weight.detach()[row_start:row_stop].to(torch.float64)
        )
        mse_sum += delta.square().sum()
    mse = float(mse_sum.item()) / float(out_features * in_features)
    payload_bytes = spqr_payload_bytes(
        out_features,
        in_features,
        nnz,
        group_size=group_size,
        row_group_size=row_group_size,
    )
    stats = {
        "layout_version": layout_version,
        "damp": damp_used,
        "fallback": fallback,
        "nnz": nnz,
        "outlier_ratio": float(nnz) / float(out_features * in_features),
        "stored_bpw": 8.0 * payload_bytes / float(out_features * in_features),
        "payload_bytes": int(payload_bytes),
        "mse": mse,
    }
    return SpQRQuantResult(
        qweight=qweight.contiguous(),
        group_codes=group_codes.contiguous(),
        ss=ss.contiguous(),
        zs=zs.contiguous(),
        sz=sz.contiguous(),
        zz=zz.contiguous(),
        rows=csr_rows.contiguous(),
        cols=csr_cols.contiguous(),
        vals=csr_vals.contiguous(),
        quantized_weight=decoded_cpu,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
        group_size=group_size,
        row_group_size=row_group_size,
        layout_version=layout_version,
        stats=stats,
    )


class SpQR(GPTQ):
    """Calibrated SpQR task sharing GPTQ's Hessian capture."""

    def quantize(self, blocksize: Optional[int] = None):
        del blocksize
        start = time.time()
        target_device = getattr(self.module, "target_device", None)
        if target_device is None:
            target_device = self.module.weight.device
        target_device = torch.device(target_device)
        weight = self.clone_module(device=target_device)
        hessian = None
        if self.nsamples > 0:
            try:
                hessian = self.finalize_hessian(target_device=target_device)
                self._release_deferred_hessian_sources()
            except RuntimeError:
                hessian = None
        result = fit_spqr_weight(
            weight,
            hessian,
            bits=int(self.qcfg.bits),
            group_size=int(self.qcfg.group_size),
            row_group_size=int(self.qcfg.row_group_size),
            outlier_relative_threshold=float(self.qcfg.outlier_relative_threshold),
            simplified_outliers=bool(self.qcfg.simplified_outliers),
            damp_percent=float(self.qcfg.damp_percent),
            damp_auto_increment=float(self.qcfg.damp_auto_increment),
            layout_version=str(self.qcfg.layout_version),
        )
        duration = time.time() - start
        self.H = None
        self._device_hessian_partials.clear()
        self._device_hessian_partial_ready.clear()
        result.stats["duration"] = duration
        return result, duration, float(result.stats.get("mse", 0.0))
