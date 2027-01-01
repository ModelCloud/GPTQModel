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
import torch.nn as nn
from torch.nn.modules.conv import _ConvNd

from gptqmodel_torch.layout import is_transformers_conv1d

from ..utils.logger import setup_logger
from ..utils.p2p import safe_move_to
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
        raise ValueError(f"SpQR outlier_relative_threshold must be a non-negative number or inf, got {value!r}.")
    value = float(value)
    if math.isnan(value) or value < 0.0:
        raise ValueError(f"SpQR outlier_relative_threshold must be non-negative and not NaN, got {value!r}.")
    return value


def _column_variance(work: torch.Tensor) -> torch.Tensor:
    """Column variance with a bounded workspace.

    ``torch.var(dim=0)`` over a full projection allocates several full-size
    temporaries internally on CUDA.  Reducing independent column chunks keeps
    the per-column reduction order and bounds the transient to a small slice.
    """

    columns = int(work.shape[1])
    variance = torch.empty((columns,), dtype=torch.float32, device=work.device)
    chunk_columns = 128
    for start in range(0, columns, chunk_columns):
        stop = min(start + chunk_columns, columns)
        variance[start:stop] = work[:, start:stop].var(dim=0, correction=0)
    return variance


def _all_finite(tensor: torch.Tensor) -> bool:
    """Finite check over bounded row chunks to avoid a full-size bool buffer."""

    if tensor.ndim <= 1 or tensor.numel() == 0:
        return bool(torch.isfinite(tensor).all())
    rows_per_chunk = max(1, (1 << 20) // max(1, int(tensor.shape[-1])))
    for start in range(0, int(tensor.shape[0]), rows_per_chunk):
        stop = min(start + rows_per_chunk, int(tensor.shape[0]))
        if not bool(torch.isfinite(tensor[start:stop]).all()):
            return False
    return True


def _fit_first_level(values: torch.Tensor, valid: Optional[torch.Tensor] = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit one asymmetric 3-bit affine grid per row.

    Rows whose span fits within the relative precision of the stored FP16
    metadata use their midpoint. This keeps near-constant one-sided rows
    from requiring a large zero point and a tiny scale.
    """

    if valid is None:
        minimum, maximum = values.aminmax(dim=1)
    else:
        has_any = valid.any(dim=1)
        minimum = torch.where(valid, values, float("inf")).amin(dim=1)
        maximum = torch.where(valid, values, -float("inf")).amax(dim=1)
        minimum = torch.where(has_any, minimum, 0)
        maximum = torch.where(has_any, maximum, 0)
    span = maximum - minimum
    single_value = span <= minimum.abs() * torch.finfo(torch.float16).eps
    safe_span = torch.where(single_value, torch.ones_like(span), span)
    scale = safe_span / SPQR_MAX_CODE
    zero = -minimum / scale

    midpoint = minimum + 0.5 * span
    constant_scale = torch.where(midpoint != 0, midpoint.abs(), 1)
    scale = torch.where(single_value, constant_scale, scale)
    zero = torch.where(single_value, midpoint < 0, zero)
    if not bool(torch.isfinite(scale).all()) or not bool(torch.isfinite(zero).all()):
        raise ValueError("SpQR affine grid parameters are not finite.")
    if bool((scale <= 0).any()):
        raise ValueError("SpQR affine grid scale underflowed to zero.")
    return scale.to(torch.float32), zero.to(torch.float32)


def _encode_affine(values: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    codes = torch.round(values / scale + zero).clamp_(0, SPQR_MAX_CODE)
    decoded = scale * (codes - zero)
    return codes, decoded


def _first_level_errors(
    values: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    inv_diag: torch.Tensor,
) -> torch.Tensor:
    codes, decoded = _encode_affine(values, scale.unsqueeze(1), zero.unsqueeze(1))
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
            sub_error = _first_level_errors(subset, sub_scale, sub_zero, inv_diag[keep])
            leave_one_out[:, dropped] = sub_error
    improvement = baseline.unsqueeze(1) - leave_one_out
    return improvement > threshold


def _fit_second_level(
    values: torch.Tensor,
    row_group_size: int,
    *,
    informative: Optional[torch.Tensor] = None,
    exact_zero: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit and encode first-level parameters using the stored FP16 grids."""

    rows = values.numel()
    tail = (-rows) % row_group_size
    blocks = torch.cat((values, values[-1:].expand(tail))).reshape(-1, row_group_size)
    if informative is not None:
        active = torch.cat((informative, informative[-1:].expand(tail))).view_as(blocks)
        smallest = torch.where(active, blocks, float("inf")).amin(dim=1, keepdim=True)
        # Borrow a live scale for rows whose first-level scale is a placeholder.
        blocks = torch.where(active | ~active.any(dim=1, keepdim=True), blocks, smallest)

    scale, zero = _fit_first_level(blocks)
    if exact_zero:
        minimum, maximum = blocks.aminmax(dim=1)
        rounded_zero = zero.round()
        anchor = (blocks == 0).any(dim=1) & (zero != rounded_zero)
        # An integer second-level zero point gives a literal first-level zero.
        # Widen the grid to retain both endpoints after snapping the offset.
        anchored_zero = torch.where(minimum < 0, rounded_zero.clamp_min(1), 0)
        anchored_zero = torch.where(maximum > 0, anchored_zero.clamp_max(SPQR_MAX_CODE - 1), SPQR_MAX_CODE)
        anchored_scale = torch.maximum(
            -minimum / anchored_zero.clamp_min(1),
            maximum / (SPQR_MAX_CODE - anchored_zero).clamp_min(1),
        )
        scale = torch.where(anchor, anchored_scale, scale)
        zero = torch.where(anchor, anchored_zero, zero)
    scale16, zero16 = scale.half(), zero.half()
    fits = scale16.isfinite() & zero16.isfinite() & (scale16 > 0)
    if not bool(fits.all()):
        # A narrow one-sided span can require an offset above the FP16 range.
        # Anchor that grid at zero and spend the code range on the magnitude.
        minimum, maximum = blocks.aminmax(dim=1)
        retry = ~fits & ((minimum >= 0) | (maximum <= 0))
        magnitude = torch.maximum(minimum.abs(), maximum.abs())
        endpoint_scale = (magnitude / SPQR_MAX_CODE).half()
        endpoint_zero = torch.where(maximum <= 0, SPQR_MAX_CODE, 0).half()
        scale16 = torch.where(retry, endpoint_scale, scale16)
        zero16 = torch.where(retry, endpoint_zero, zero16)
        if not bool((scale16.isfinite() & zero16.isfinite()).all()):
            raise ValueError("SpQR second-level FP16 parameters overflow.")
        if bool((scale16 <= 0).any()):
            raise ValueError("SpQR second-level scale underflowed to zero in FP16.")
    codes, decoded = _encode_affine(blocks, scale16.float()[:, None], zero16.float()[:, None])
    if not bool(decoded.isfinite().all()):
        raise ValueError("SpQR second-level grid produced non-finite first-level parameters.")
    return scale16, zero16, codes.flatten()[:rows], decoded.flatten()[:rows]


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
    if not _all_finite(weight):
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
        raise ValueError(f"SpQR layout_version must be {SPQR_LAYOUT_VERSION!r}, got {layout_version!r}.")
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
        if not _all_finite(hessian):
            raise ValueError("SpQR hessian must contain only finite values.")
        hessian_work = hessian.detach().to(device=device, dtype=torch.float32, copy=True)
        diag = hessian_work.diagonal()
        if bool((diag > 0).any()):
            dead = diag == 0
            if bool(dead.any()):
                work[:, dead] = 0.0
                hessian_work[dead, dead] = 1.0
            factor, used = recover_damped_hessian_factor(
                hessian_work,
                damp_percent=float(damp_percent),
                damp_auto_increment=float(damp_auto_increment),
                name="spqr",
            )
            if factor is not None and _all_finite(factor):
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
        variance = _column_variance(work)
        scale_factor = (variance / inverse_diag.square()).mean()
        if not bool(torch.isfinite(scale_factor)) or float(scale_factor) <= 0.0:
            # Identical or single-row weights have zero cross-row variance.
            # Fall back to column magnitude so a finite threshold does not
            # turn every nonzero quantization error into an outlier.
            scale_factor = (work.square().mean(dim=0) / inverse_diag.square()).mean()
        tau = float(threshold * float(scale_factor.item())) if bool(torch.isfinite(scale_factor)) else 0.0
        use_outliers = True

    # Codes are bounded to 0..7; one byte per code keeps the solver's dense
    # code buffers an order of magnitude smaller than int64 storage.
    q_codes = torch.zeros((out_features, in_features), dtype=torch.uint8, device=device)
    s_codes = torch.zeros((out_features, groups), dtype=torch.uint8, device=device)
    z_codes = torch.zeros((out_features, groups), dtype=torch.uint8, device=device)
    ss = torch.ones((row_groups, groups), dtype=torch.float16, device=device)
    zs = torch.zeros_like(ss)
    sz = torch.ones_like(ss)
    zz = torch.zeros_like(ss)
    decoded_cpu = torch.empty((out_features, in_features), dtype=source_dtype, device=device)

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
        informative = ((group_values != 0) & ~candidate).any(dim=1)
        ss[:, group_index], zs[:, group_index], s_codes[:, group_index], s_hat = _fit_second_level(
            scale, row_group_size, informative=informative
        )
        sz[:, group_index], zz[:, group_index], z_codes[:, group_index], z_hat = _fit_second_level(
            zero, row_group_size, exact_zero=True
        )
        if bool((s_hat <= 0).any()):
            raise ValueError("SpQR second-level grid underflowed a first-level scale.")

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
                    if bool(((values[is_outlier] != 0) & (stored_outliers == 0)).any()):
                        raise ValueError("SpQR sparse outlier values underflow FP16.")
                    rounded_outliers = torch.zeros_like(values)
                    rounded_outliers[is_outlier] = stored_outliers.to(dtype=torch.float32)
                    code = torch.where(is_outlier, torch.zeros_like(code), code)
                    decoded = torch.where(is_outlier, rounded_outliers, decoded)
                    error = (values - decoded) / inverse_diag[column]
                    outlier_rows.append(torch.nonzero(is_outlier, as_tuple=False).flatten().to(torch.int32))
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
            decoded_cpu[:, column] = decoded
            group_errors[:, offset] = error
            if hessian_factor is not None and offset + 1 < width:
                next_stop = stop
                if column + 1 < next_stop:
                    work[:, column + 1 : next_stop] -= error.unsqueeze(1) * hessian_factor[
                        column, column + 1 : next_stop
                    ].unsqueeze(0)
        if hessian_factor is not None and stop < in_features:
            # In-place addmm uses the FP32 operands even under ambient autocast.
            work[:, stop:].addmm_(group_errors, hessian_factor[start:stop, stop:], alpha=-1)
        del group_errors, group_values, scale, zero, s_hat, z_hat

    # Convert sparse entries to FP16 and sort deterministically by (row, column).
    if outlier_rows:
        rows_flat = torch.cat(outlier_rows, dim=0)
        outlier_rows.clear()
        cols_flat = torch.cat(outlier_cols, dim=0)
        outlier_cols.clear()
        vals16 = torch.cat(outlier_vals, dim=0)
        outlier_vals.clear()
        del outlier_rows, outlier_cols, outlier_vals
        if not bool(torch.isfinite(vals16).all()):
            raise ValueError("SpQR sparse outlier values overflow FP16.")
        # Entries were appended in ascending column order and each column's
        # nonzero rows are ascending, so a stable sort by row alone yields the
        # same (row, column) order without a composite int64 key.
        order = torch.argsort(rows_flat, stable=True)
        rows_flat = rows_flat[order].to(torch.int32)
        cols_flat = cols_flat[order].to(torch.int32)
        vals16 = vals16[order]
        del order
        counts = torch.bincount(rows_flat.to(torch.int64), minlength=out_features)
        csr_rows = torch.zeros((out_features + 1,), dtype=torch.int32, device=device)
        csr_rows[1:] = torch.cumsum(counts, dim=0).to(torch.int32)
        csr_cols = cols_flat
        csr_vals = vals16
        del rows_flat, cols_flat, counts
    else:
        csr_rows = torch.zeros((out_features + 1,), dtype=torch.int32, device=device)
        csr_cols = torch.empty((0,), dtype=torch.int32, device=device)
        csr_vals = torch.empty((0,), dtype=torch.float16, device=device)

    qweight = pack_codes(q_codes, bits=bits)
    group_codes = pack_group_codes(s_codes, z_codes)
    del q_codes, s_codes, z_codes
    nnz = int(csr_cols.numel())
    if not _all_finite(decoded_cpu):
        if source_dtype == torch.float32:
            raise ValueError("SpQR quantization produced non-finite decoded weights.")
        raise ValueError(f"SpQR decoded weights overflow the source dtype {source_dtype}.")
    mse_sum = torch.zeros((), dtype=torch.float64, device=device)
    chunk_rows = max(1, (1 << 18) // max(1, in_features))
    for row_start in range(0, out_features, chunk_rows):
        row_stop = min(row_start + chunk_rows, out_features)
        source_rows = weight.detach()[row_start:row_stop].to(torch.float64)
        decoded_rows = decoded_cpu[row_start:row_stop].to(torch.float64)
        decoded_rows.sub_(source_rows)
        decoded_rows.square_()
        mse_sum += decoded_rows.sum()
        del source_rows, decoded_rows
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
        weight = self._source_weight(target_device)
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

    def _source_weight(self, target_device: torch.device) -> torch.Tensor:
        """Return the module weight in its source dtype for the SpQR solver.

        ``GPTQ.clone_module`` widens the weight to FP32 because GPTQ's block
        solver mutates that copy in place.  ``fit_spqr_weight`` builds its own
        FP32 working plane and writes the replay weight back in the source
        dtype, so widening here would hold a second full FP32 plane and force
        an extra replay cast.  Keep the read-only source tensor and only
        copy when the module layout requires a transposed or padded view.
        """

        weight = self.module.weight.data
        if isinstance(self.module, nn.Embedding):
            weight = weight.t()
        if isinstance(self.module, _ConvNd):
            weight = weight.flatten(1)
        if is_transformers_conv1d(self.module):
            weight = weight.t()
        if self._tp_pad_cols:
            pad = torch.zeros(
                (weight.shape[0], self._tp_pad_cols),
                dtype=weight.dtype,
                device=weight.device,
            )
            weight = torch.cat((weight, pad), dim=1)
        weight = safe_move_to(weight, target_device, dtype=weight.dtype)
        if not weight.is_contiguous():
            weight = weight.contiguous()
        return weight
