# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed per-cluster affine codec for RPTQ (layout ``rptq-cluster-v1``).

Each projection stores signed weight codes in cluster-reordered input-column
order, one affine scale/zero pair per output row and input cluster, the input
column permutation, cluster boundaries, and optional activation parameters.
Codes use a little-endian bit stream across columns; for 4-bit codes the even
column occupies the low nibble and the odd column the high nibble.
"""

from __future__ import annotations

import math
from math import gcd
from typing import Optional

import torch


LAYOUT_ID = "rptq-cluster-v1"
LAYOUT_VERSION = 1
SUPPORTED_BITS = (2, 3, 4, 8)
SUPPORTED_ACTIVATION_BITS = (3, 4, 8, 16)

SCALE_FLOOR = 1e-4
SCALE_CEIL = 1e4
ZERO_BUDGET = 10000.0
ZERO_MIN = -32768
ZERO_MAX = 32767

# Bound each temporary codec plane to one bounded row tile. The packed output
# and returned code tensor are sized by the caller, but the intermediate
# INT64/byte planes never need to cover more than this many elements at once.
_CODEC_CHUNK_VALUES = 1 << 20
_FINITE_CHUNK_VALUES = 1 << 20


def _row_chunk(rows: int, columns: int) -> int:
    return max(1, min(rows, _CODEC_CHUNK_VALUES // max(1, columns)))


def _isfinite_chunked(tensor: torch.Tensor) -> bool:
    """Check finiteness in bounded row slices instead of full planes."""

    if tensor.numel() == 0:
        return True
    if tensor.ndim < 2:
        return bool(torch.isfinite(tensor).all())
    rows = int(tensor.shape[0])
    per_row = int(tensor.numel() // rows) if rows else 0
    rows_per_chunk = max(1, min(rows, _FINITE_CHUNK_VALUES // max(1, per_row)))
    for start in range(0, rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, rows)
        if not bool(torch.isfinite(tensor[start:stop]).all()):
            return False
    return True


def _validate_bits(bits, *, activation=False) -> int:
    supported = SUPPORTED_ACTIVATION_BITS if activation else SUPPORTED_BITS
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in supported:
        kind = "activation bits" if activation else "bits"
        raise ValueError(f"RPTQ {kind} must be one of {supported}, got {bits!r}.")
    return bits


def _validate_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"RPTQ {name} must be a positive integer, got {value!r}.")
    return value


def packed_bytes(in_features: int, bits: int) -> int:
    """Return the number of bytes needed for ``in_features`` packed codes."""

    in_features = _validate_positive_int(in_features, "in_features")
    bits = _validate_bits(bits)
    return (in_features * bits + 7) // 8


def _cluster_sizes(in_features: int, clusters: int) -> list[int]:
    in_features = _validate_positive_int(in_features, "in_features")
    clusters = _validate_positive_int(clusters, "clusters")
    if clusters > in_features:
        raise ValueError(f"RPTQ clusters ({clusters}) cannot exceed in_features ({in_features}).")
    base, extra = divmod(in_features, clusters)
    return [base + (1 if index < extra else 0) for index in range(clusters)]


def balanced_bounds(in_features: int, clusters: int, *, device=None) -> torch.Tensor:
    """Return deterministic balanced cluster boundaries ``[clusters + 1]``."""

    sizes = _cluster_sizes(in_features, clusters)
    offsets = [0]
    for size in sizes:
        offsets.append(offsets[-1] + size)
    return torch.tensor(offsets, dtype=torch.int32, device=device)


def payload_bytes(
    out_features: int,
    in_features: int,
    clusters: int,
    bits: int,
    *,
    activation_bits: int = 16,
    bias: bool = False,
) -> int:
    """Physical payload bytes for one RPTQ projection.

    Counts packed codes, FP16 weight scales, INT16 weight zeros, FP16
    activation scales, INT16 activation zeros, INT32 permutation and INT32
    cluster boundaries.  Bias, when present, is counted as FP32.
    """

    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    clusters = _validate_positive_int(clusters, "clusters")
    if clusters > in_features:
        raise ValueError(f"RPTQ clusters ({clusters}) cannot exceed in_features ({in_features}).")
    bits = _validate_bits(bits)
    _validate_bits(activation_bits, activation=True)
    total = out_features * packed_bytes(in_features, bits)
    total += out_features * clusters * 4
    total += clusters * 4
    total += in_features * 4
    total += (clusters + 1) * 4
    if bias:
        total += out_features * 4
    return total


def stored_bpw(
    out_features: int,
    in_features: int,
    clusters: int,
    bits: int,
    *,
    activation_bits: int = 16,
    bias: bool = False,
) -> float:
    """Stored bits per weight including all RPTQ metadata."""

    payload = payload_bytes(
        out_features,
        in_features,
        clusters,
        bits,
        activation_bits=activation_bits,
        bias=bias,
    )
    return 8.0 * payload / (out_features * in_features)


def fit_affine_params(
    low: torch.Tensor,
    high: torch.Tensor,
    bits: int,
    *,
    activation: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return stored FP16 scale and INT16 zero point for ``[low, high]``.

    ``scale`` is rounded to FP16 before it is used for the zero point, so the
    encoder and decoder share the exact stored scale.  Constant clusters use a
    safe scale ``max(|v|, SCALE_FLOOR) / 2**(bits - 1)`` instead of a zero
    range, avoiding saturated zero points.
    """

    bits = _validate_bits(bits, activation=activation)
    if not isinstance(low, torch.Tensor) or not isinstance(high, torch.Tensor):
        raise TypeError("RPTQ affine bounds must be torch tensors.")
    if low.shape != high.shape:
        raise ValueError(
            f"RPTQ affine bounds must have identical shapes, got {tuple(low.shape)} and {tuple(high.shape)}."
        )
    if low.numel() == 0:
        raise ValueError("RPTQ affine bounds must be non-empty.")

    work_dtype = torch.float64
    low_w = low.to(device=low.device, dtype=work_dtype)
    high_w = high.to(device=high.device, dtype=work_dtype)
    if not bool(torch.isfinite(low_w).all()) or not bool(torch.isfinite(high_w).all()):
        raise ValueError("RPTQ affine bounds must be finite.")
    if bool((high_w < low_w).any()):
        raise ValueError("RPTQ affine upper bound must not be below the lower bound.")
    if activation and bits == 16:
        return (
            torch.ones_like(low, dtype=torch.float16),
            torch.zeros_like(low, dtype=torch.int16),
        )

    qmax = float(1 << bits)
    code_midpoint = float(1 << (bits - 1))
    constant = high_w == low_w
    span_scale = (high_w - low_w) / qmax
    value_midpoint = (low_w + high_w) * 0.5
    # Keep the zero point inside the author-reference budget whenever the
    # magnitude allows it; otherwise a near-constant large value would clamp
    # its zero point and lose the offset entirely.
    # FP16 rounding can round the scale down by up to one half-ULP (~0.05%),
    # so leave a 0.1% margin for the zero-point budget.
    offset_scale = value_midpoint.abs() / (ZERO_BUDGET * 0.999)
    safe_scale = torch.clamp(low_w.abs(), min=SCALE_FLOOR) / code_midpoint
    raw_scale = torch.where(constant, safe_scale, torch.maximum(span_scale, offset_scale))
    if not bool(torch.isfinite(raw_scale).all()) or bool((raw_scale <= 0).any()):
        raise ValueError("RPTQ affine scale is non-finite or non-positive.")
    raw_scale = torch.clamp(raw_scale, min=SCALE_FLOOR, max=SCALE_CEIL)

    scale16 = raw_scale.to(torch.float16)
    if not bool(torch.isfinite(scale16).all()) or bool((scale16 <= 0).any()):
        raise ValueError("RPTQ affine scale overflowed or is non-positive.")
    scale = scale16.to(torch.float64)

    zero_f = -torch.round((low_w + high_w) / (2.0 * scale))
    if not bool(torch.isfinite(zero_f).all()):
        raise ValueError("RPTQ affine zero point is non-finite.")
    if bool((zero_f < ZERO_MIN).any()) or bool((zero_f > ZERO_MAX).any()):
        raise ValueError(
            "RPTQ affine zero point exceeds the INT16 range; the cluster offset "
            "cannot be stored with the configured scale limits."
        )
    zero = zero_f.to(torch.int16)
    return scale16.contiguous(), zero.contiguous()


def fit_affine_params_with_zero(
    low: torch.Tensor,
    high: torch.Tensor,
    bits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit an affine grid that represents zero exactly inside ``[low, high]``.

    Used when a cluster contains a dead input column whose weight is zeroed.
    The grid spans ``min(low, 0) .. max(high, 0)`` over ``2**bits - 1`` steps
    so that both range endpoints and zero land on integer codes.
    """

    bits = _validate_bits(bits)
    if not isinstance(low, torch.Tensor) or not isinstance(high, torch.Tensor):
        raise TypeError("RPTQ affine bounds must be torch tensors.")
    if low.shape != high.shape:
        raise ValueError(
            f"RPTQ affine bounds must have identical shapes, got {tuple(low.shape)} and {tuple(high.shape)}."
        )
    if low.numel() == 0:
        raise ValueError("RPTQ affine bounds must be non-empty.")
    work_dtype = torch.float64
    low_w = low.to(device=low.device, dtype=work_dtype)
    high_w = high.to(device=high.device, dtype=work_dtype)
    if not bool(torch.isfinite(low_w).all()) or not bool(torch.isfinite(high_w).all()):
        raise ValueError("RPTQ affine bounds must be finite.")
    if bool((high_w < low_w).any()):
        raise ValueError("RPTQ affine upper bound must not be below the lower bound.")
    low_w = torch.minimum(low_w, torch.zeros_like(low_w))
    high_w = torch.maximum(high_w, torch.zeros_like(high_w))
    code_lo = float(-(1 << (bits - 1)))
    steps = float((1 << bits) - 1)
    span = high_w - low_w
    scale_f = torch.where(
        span > 0,
        span / steps,
        torch.clamp(low_w.abs(), min=SCALE_FLOOR) / float(1 << (bits - 1)),
    )
    if not bool(torch.isfinite(scale_f).all()) or bool((scale_f <= 0).any()):
        raise ValueError("RPTQ affine scale is non-finite or non-positive.")
    scale16 = torch.clamp(scale_f, min=SCALE_FLOOR, max=SCALE_CEIL).to(torch.float16)
    if not bool(torch.isfinite(scale16).all()) or bool((scale16 <= 0).any()):
        raise ValueError("RPTQ affine scale overflowed or is non-positive.")
    scale = scale16.to(torch.float64)
    zero_f = code_lo - torch.round(low_w / scale)
    code_hi = float((1 << (bits - 1)) - 1)
    if bool((zero_f < code_lo).any()) or bool((zero_f > code_hi).any()):
        raise ValueError("RPTQ zero-representing affine grid produced a zero point outside the code range.")
    if bool((zero_f < ZERO_MIN).any()) or bool((zero_f > ZERO_MAX).any()):
        raise ValueError("RPTQ affine zero point exceeds the INT16 range.")
    return scale16.contiguous(), zero_f.to(torch.int16).contiguous()


def quantize_affine(
    values: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    bits: int,
) -> torch.Tensor:
    """Quantize ``values`` with the stored affine parameters into signed codes."""

    bits = _validate_bits(bits)
    if not isinstance(values, torch.Tensor):
        raise TypeError("RPTQ values must be a torch tensor.")
    if not values.is_floating_point():
        raise TypeError("RPTQ values must be a floating tensor.")
    if not _isfinite_chunked(values):
        raise ValueError("RPTQ values must be finite.")
    work_dtype = torch.float64 if values.dtype == torch.float64 or scale.dtype == torch.float64 else torch.float32
    work = values.to(work_dtype, copy=True)
    scale_f = scale.to(device=values.device, dtype=work_dtype)
    zero_f = zero.to(device=values.device, dtype=work_dtype)
    if not bool(torch.isfinite(scale_f).all()) or bool((scale_f <= 0).any()):
        raise ValueError("RPTQ affine scale must be finite and positive.")
    if not bool(torch.isfinite(zero_f).all()):
        raise ValueError("RPTQ affine zero point must be finite.")
    code_lo = -(1 << (bits - 1))
    code_hi = (1 << (bits - 1)) - 1
    work.div_(scale_f)
    work.round_()
    work.add_(zero_f)
    work.clamp_(min=code_lo, max=code_hi)
    return work.to(torch.int32)


def dequantize_affine(
    codes: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
) -> torch.Tensor:
    """Decode signed affine codes back to float32 values."""

    if not isinstance(codes, torch.Tensor):
        raise TypeError("RPTQ codes must be a torch tensor.")
    if codes.is_floating_point() or codes.dtype == torch.bool:
        raise TypeError("RPTQ codes must be an integer tensor.")
    if not torch.is_floating_point(scale):
        raise TypeError("RPTQ affine scale must be a floating tensor.")
    work_dtype = torch.float64 if scale.dtype == torch.float64 else torch.float32
    work = codes.to(work_dtype)
    scale_f = scale.to(device=codes.device, dtype=work_dtype)
    zero_f = zero.to(device=codes.device, dtype=work_dtype)
    work.sub_(zero_f)
    work.mul_(scale_f)
    return work


def _stream_layout(columns: int, bits: int):
    step = gcd(8, bits)
    codes_per_chunk = 8 // step
    bytes_per_chunk = bits * codes_per_chunk // 8
    chunks = math.ceil(columns / codes_per_chunk)
    return codes_per_chunk, bytes_per_chunk, chunks, chunks * bytes_per_chunk


def _validate_codes(codes: torch.Tensor, bits: int) -> tuple[int, int]:
    if not isinstance(codes, torch.Tensor):
        raise TypeError("RPTQ codes must be a torch tensor.")
    if codes.ndim != 2:
        raise ValueError("RPTQ codes must be two-dimensional.")
    rows, columns = codes.shape
    if rows <= 0 or columns <= 0:
        raise ValueError("RPTQ codes must have positive dimensions.")
    if codes.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("RPTQ codes must be an integer tensor.")
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    rows_per_chunk = _row_chunk(rows, columns)
    for start in range(0, rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, rows)
        chunk = codes[start:stop]
        if bool(((chunk < lo) | (chunk > hi)).any()):
            raise ValueError(f"RPTQ signed codes out of range [{lo}, {hi}] for {bits}-bit.")
    return int(rows), int(columns)


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack signed codes ``[rows, columns]`` into a ``uint8`` bit stream."""

    bits = _validate_bits(bits)
    rows, columns = _validate_codes(codes, bits)
    nbytes = packed_bytes(columns, bits)
    packed = torch.empty((rows, nbytes), dtype=torch.uint8, device=codes.device)
    rows_per_chunk = _row_chunk(rows, columns)
    if bits == 8:
        for start in range(0, rows, rows_per_chunk):
            stop = min(start + rows_per_chunk, rows)
            out = packed[start:stop]
            out.copy_(codes[start:stop])
            out.add_(128)
        return packed
    if bits == 4:
        padded_columns = columns + (columns & 1)
        scratch = torch.zeros(
            (rows_per_chunk, padded_columns),
            dtype=torch.uint8,
            device=codes.device,
        )
        for start in range(0, rows, rows_per_chunk):
            stop = min(start + rows_per_chunk, rows)
            chunk_rows = stop - start
            body = scratch[:chunk_rows, :columns]
            body.copy_(codes[start:stop])
            body.add_(8)
            high = scratch[:chunk_rows, 1::2]
            high.mul_(16)
            out = packed[start:stop]
            out.copy_(scratch[:chunk_rows, 0::2])
            out.bitwise_or_(high)
        return packed
    codes_per_chunk, bytes_per_chunk, chunks, full_bytes = _stream_layout(columns, bits)
    offset = 1 << (bits - 1)
    padded_columns = chunks * codes_per_chunk
    for start in range(0, rows, rows_per_chunk):
        stop = min(start + rows_per_chunk, rows)
        chunk_rows = stop - start
        unsigned = codes[start:stop].to(torch.int64) + offset
        if padded_columns != columns:
            padded = torch.zeros((chunk_rows, padded_columns), dtype=torch.int64, device=codes.device)
            padded[:, :columns] = unsigned
        else:
            padded = unsigned
        blocks = padded.view(chunk_rows, chunks, codes_per_chunk)
        values = torch.zeros((chunk_rows, chunks), dtype=torch.int64, device=codes.device)
        for index in range(codes_per_chunk):
            values = values | (blocks[:, :, index] << (index * bits))
        out = torch.empty(
            (chunk_rows, chunks, bytes_per_chunk),
            dtype=torch.uint8,
            device=codes.device,
        )
        for byte_index in range(bytes_per_chunk):
            out[:, :, byte_index] = ((values >> (8 * byte_index)) & 0xFF).to(torch.uint8)
        packed[start:stop] = out.view(chunk_rows, full_bytes)[:, :nbytes]
    return packed


def _validate_padding(packed: torch.Tensor, columns: int, bits: int) -> None:
    used_bits = (columns * bits) % 8
    if used_bits and bool((packed[:, -1] >> used_bits).any()):
        raise ValueError("RPTQ packed codes have non-zero padding bits.")


def unpack_codes(
    packed: torch.Tensor,
    out_features: int,
    in_features: int,
    bits: int,
    *,
    check_padding: bool = True,
) -> torch.Tensor:
    """Unpack a ``uint8`` stream into signed codes ``[rows, columns]``."""

    bits = _validate_bits(bits)
    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    if not isinstance(packed, torch.Tensor):
        raise TypeError("RPTQ packed codes must be a torch tensor.")
    if packed.dtype != torch.uint8:
        raise ValueError("RPTQ packed codes must have dtype torch.uint8.")
    expected = packed_bytes(in_features, bits)
    if packed.ndim != 2 or tuple(packed.shape) != (out_features, expected):
        raise ValueError(f"RPTQ packed codes must have shape {(out_features, expected)}, got {tuple(packed.shape)}.")
    if check_padding:
        _validate_padding(packed, in_features, bits)
    signed_out = torch.empty((out_features, in_features), dtype=torch.int32, device=packed.device)
    rows_per_chunk = _row_chunk(out_features, in_features)
    if bits == 8:
        for start in range(0, out_features, rows_per_chunk):
            stop = min(start + rows_per_chunk, out_features)
            out = signed_out[start:stop]
            out.copy_(packed[start:stop])
            out.sub_(128)
        return signed_out
    if bits == 4:
        pairs = in_features // 2
        odd = in_features & 1
        for start in range(0, out_features, rows_per_chunk):
            stop = min(start + rows_per_chunk, out_features)
            chunk = packed[start:stop]
            out = signed_out[start:stop]
            if pairs:
                even = out[:, 0 : 2 * pairs : 2]
                even.copy_(chunk[:, :pairs])
                even.bitwise_and_(0x0F)
                even.sub_(8)
                odd_columns = out[:, 1 : 2 * pairs : 2]
                odd_columns.copy_(chunk[:, :pairs])
                odd_columns.bitwise_right_shift_(4)
                odd_columns.sub_(8)
            if odd:
                last = out[:, -1]
                last.copy_(chunk[:, pairs])
                last.bitwise_and_(0x0F)
                last.sub_(8)
        return signed_out
    codes_per_chunk, bytes_per_chunk, chunks, full_bytes = _stream_layout(in_features, bits)
    padded_columns = chunks * codes_per_chunk
    mask = (1 << bits) - 1
    offset = 1 << (bits - 1)
    for start in range(0, out_features, rows_per_chunk):
        stop = min(start + rows_per_chunk, out_features)
        chunk_rows = stop - start
        if expected == full_bytes:
            padded = packed[start:stop]
        else:
            padded = torch.zeros((chunk_rows, full_bytes), dtype=torch.uint8, device=packed.device)
            padded[:, :expected] = packed[start:stop]
        blocks = padded.view(chunk_rows, chunks, bytes_per_chunk)
        values = torch.zeros((chunk_rows, chunks), dtype=torch.int64, device=packed.device)
        for byte_index in range(bytes_per_chunk):
            values = values | (blocks[:, :, byte_index].to(torch.int64) << (8 * byte_index))
        unsigned = torch.zeros(
            (chunk_rows, padded_columns),
            dtype=torch.int64,
            device=packed.device,
        )
        for index in range(codes_per_chunk):
            unsigned[:, index::codes_per_chunk] = (values >> (index * bits)) & mask
        signed_out[start:stop] = unsigned[:, :in_features] - offset
    return signed_out


def validate_rptq_tensors(
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    perm: torch.Tensor,
    bounds: torch.Tensor,
    act_scales: torch.Tensor,
    act_zeros: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
    clusters: int,
    bits: int,
    activation_bits: int,
    check_padding: bool = True,
) -> None:
    """Validate every persistent tensor of an RPTQ projection."""

    bits = _validate_bits(bits)
    activation_bits = _validate_bits(activation_bits, activation=True)
    in_features = _validate_positive_int(in_features, "in_features")
    out_features = _validate_positive_int(out_features, "out_features")
    clusters = _validate_positive_int(clusters, "clusters")
    if clusters > in_features:
        raise ValueError(f"RPTQ clusters ({clusters}) cannot exceed in_features ({in_features}).")
    tensors = {
        "codes": codes,
        "scales": scales,
        "zeros": zeros,
        "perm": perm,
        "bounds": bounds,
        "act_scales": act_scales,
        "act_zeros": act_zeros,
    }
    for name, tensor in tensors.items():
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"RPTQ {name} must be a torch tensor.")
    devices = {tensor.device for tensor in tensors.values()}
    if len(devices) != 1:
        raise ValueError(
            f"RPTQ persistent tensors must all be on the same device, got {sorted(str(device) for device in devices)}."
        )
    expected_codes = (out_features, packed_bytes(in_features, bits))
    if tuple(codes.shape) != expected_codes or codes.dtype != torch.uint8:
        raise ValueError(f"RPTQ codes must be uint8 {expected_codes}, got {codes.dtype} {tuple(codes.shape)}.")
    if check_padding:
        _validate_padding(codes, in_features, bits)
    if tuple(scales.shape) != (out_features, clusters) or scales.dtype != torch.float16:
        raise ValueError(
            f"RPTQ scales must be float16 {(out_features, clusters)}, got {scales.dtype} {tuple(scales.shape)}."
        )
    if tuple(zeros.shape) != (out_features, clusters) or zeros.dtype != torch.int16:
        raise ValueError(
            f"RPTQ zeros must be int16 {(out_features, clusters)}, got {zeros.dtype} {tuple(zeros.shape)}."
        )
    if not bool(torch.isfinite(scales).all()) or bool((scales <= 0).any()):
        raise ValueError("RPTQ weight scales must be finite and positive.")
    if tuple(perm.shape) != (in_features,) or perm.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"RPTQ perm must be int32/int64 ({in_features},), got {perm.dtype} {tuple(perm.shape)}.")
    if bool((perm < 0).any()) or bool((perm >= in_features).any()):
        raise ValueError("RPTQ permutation indices are out of range.")
    sorted_perm = torch.sort(perm.to(torch.int64), stable=True).values
    if not torch.equal(sorted_perm, torch.arange(in_features, dtype=torch.int64, device=perm.device)):
        raise ValueError("RPTQ permutation is not a bijection.")
    if tuple(bounds.shape) != (clusters + 1,) or bounds.dtype not in (torch.int32, torch.int64):
        raise ValueError(
            f"RPTQ bounds must be int32/int64 ({clusters + 1},), got {bounds.dtype} {tuple(bounds.shape)}."
        )
    if int(bounds[0]) != 0 or int(bounds[-1]) != in_features:
        raise ValueError("RPTQ bounds must start at 0 and end at in_features.")
    if bool((bounds[1:] <= bounds[:-1]).any()):
        raise ValueError("RPTQ bounds must be strictly increasing.")
    if tuple(act_scales.shape) != (clusters,) or act_scales.dtype != torch.float16:
        raise ValueError(
            f"RPTQ activation scales must be float16 ({clusters},), got {act_scales.dtype} {tuple(act_scales.shape)}."
        )
    if tuple(act_zeros.shape) != (clusters,) or act_zeros.dtype != torch.int16:
        raise ValueError(
            f"RPTQ activation zeros must be int16 ({clusters},), got {act_zeros.dtype} {tuple(act_zeros.shape)}."
        )
    if not bool(torch.isfinite(act_scales).all()) or bool((act_scales <= 0).any()):
        raise ValueError("RPTQ activation scales must be finite and positive.")


def decode_weight(
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    perm: torch.Tensor,
    bounds: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
    clusters: int,
    bits: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Decode a projection into original input-column order (oracle helper)."""

    validate_rptq_tensors(
        codes,
        scales,
        zeros,
        perm,
        bounds,
        torch.ones(clusters, dtype=torch.float16, device=scales.device),
        torch.zeros(clusters, dtype=torch.int16, device=zeros.device),
        in_features=in_features,
        out_features=out_features,
        clusters=clusters,
        bits=bits,
        activation_bits=16,
    )
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    sizes = (bounds[1:] - bounds[:-1]).to(torch.int64)
    cluster_of_column = torch.repeat_interleave(torch.arange(clusters, dtype=torch.int64, device=codes.device), sizes)
    perm_long = perm.to(torch.int64)
    original = torch.empty((out_features, in_features), dtype=dtype, device=codes.device)
    rows_per_chunk = _row_chunk(out_features, in_features)
    for start in range(0, out_features, rows_per_chunk):
        stop = min(start + rows_per_chunk, out_features)
        signed = unpack_codes(codes[start:stop], stop - start, in_features, bits)
        scale_cols = scales[start:stop].to(device=codes.device, dtype=work_dtype)[:, cluster_of_column]
        zero_cols = zeros[start:stop].to(device=codes.device, dtype=work_dtype)[:, cluster_of_column]
        decoded_perm = scale_cols * (signed.to(work_dtype) - zero_cols)
        original[start:stop, perm_long] = decoded_perm
    return original


def _dynamic_activation_bounds(bounds: torch.Tensor, columns: int) -> list[int]:
    if not isinstance(bounds, torch.Tensor) or bounds.ndim != 1 or bounds.numel() < 2:
        raise ValueError("RPTQ cluster bounds must be a 1-D tensor with at least two entries.")
    bounds_list = [int(value) for value in bounds.tolist()]
    if bounds_list[0] != 0 or bounds_list[-1] != columns:
        raise ValueError("RPTQ cluster bounds must start at 0 and end at in_features.")
    if any(bounds_list[index] >= bounds_list[index + 1] for index in range(len(bounds_list) - 1)):
        raise ValueError("RPTQ cluster bounds must be strictly increasing.")
    return bounds_list


def _dynamic_activation_inplace(
    work: torch.Tensor,
    bounds_list: list[int],
    bits: int,
    limit: float,
) -> torch.Tensor:
    midpoint = float(1 << (bits - 1))
    code_lo = -(1 << (bits - 1))
    code_hi = (1 << (bits - 1)) - 1
    for cluster in range(len(bounds_list) - 1):
        start = bounds_list[cluster]
        stop = bounds_list[cluster + 1]
        segment = work[:, start:stop]
        low = segment.amin(dim=1, keepdim=True)
        high = segment.amax(dim=1, keepdim=True)
        constant = high == low
        # Halve before summing or subtracting to keep finite FP32 endpoints
        # from overflowing before the scale or midpoint is used.
        half_low = low * 0.5
        half_high = high * 0.5
        span_scale = (half_high - half_low) / midpoint
        midpoint_value = half_low + half_high
        offset_scale = midpoint_value.abs() / (ZERO_BUDGET * 0.999)
        safe_scale = torch.clamp(low.abs(), min=SCALE_FLOOR) / midpoint
        raw_scale = torch.where(constant, safe_scale, torch.maximum(span_scale, offset_scale))
        scale = raw_scale.clamp_min(SCALE_FLOOR)
        zero = -torch.round(midpoint_value / scale)
        codes = segment / scale
        codes.round_()
        codes.add_(zero)
        codes.clamp_(min=code_lo, max=code_hi)
        codes.sub_(zero)
        codes.mul_(scale)
        segment.copy_(codes)
    return work.clamp_(min=-limit, max=limit)


def _quantize_dequantize_activations_dynamic_fp32_inplace(
    values: torch.Tensor,
    bounds: torch.Tensor,
    bits: int,
    *,
    bounds_list: Optional[list[int]] = None,
) -> torch.Tensor:
    """Mutating FP32 fast path for an owned activation tensor.

    The linear forward already owns its gathered FP32 activation plane, so it
    can reuse that plane instead of allocating a second full output copy.
    """

    bits = _validate_bits(bits, activation=True)
    if not isinstance(values, torch.Tensor) or not values.is_floating_point():
        raise TypeError("RPTQ activations must be a floating torch tensor.")
    if values.ndim != 2:
        raise ValueError(f"RPTQ activations must be 2-D [rows, in_features], got {tuple(values.shape)}.")
    if bits == 16:
        return values
    if bounds_list is None:
        bounds_list = _dynamic_activation_bounds(bounds, values.shape[1])
    elif (
        not bounds_list
        or bounds_list[0] != 0
        or bounds_list[-1] != values.shape[1]
        or any(bounds_list[index] >= bounds_list[index + 1] for index in range(len(bounds_list) - 1))
    ):
        raise ValueError("RPTQ cluster bounds must cover the activation width monotonically.")
    work = values.to(torch.float32)
    if not _isfinite_chunked(work):
        raise ValueError("RPTQ activations must be finite.")
    out = _dynamic_activation_inplace(work, bounds_list, bits, torch.finfo(torch.float32).max)
    return out.to(dtype=values.dtype)


def quantize_dequantize_activations_dynamic(
    values: torch.Tensor,
    bounds: torch.Tensor,
    bits: int,
) -> torch.Tensor:
    """Fake-quantize activations with per-row, per-cluster dynamic grids.

    Each row derives an FP32 grid from its channel range in each cluster.
    The constant-row guard keeps the scale positive.
    """

    bits = _validate_bits(bits, activation=True)
    if not isinstance(values, torch.Tensor) or not values.is_floating_point():
        raise TypeError("RPTQ activations must be a floating torch tensor.")
    if values.ndim != 2:
        raise ValueError(f"RPTQ activations must be 2-D [rows, in_features], got {tuple(values.shape)}.")
    if bits == 16:
        return values
    bounds_list = _dynamic_activation_bounds(bounds, values.shape[1])
    work = values.to(torch.float32, copy=True)
    if not _isfinite_chunked(work):
        raise ValueError("RPTQ activations must be finite.")
    out = _dynamic_activation_inplace(work, bounds_list, bits, torch.finfo(values.dtype).max)
    return out.to(dtype=values.dtype)


def quantize_dequantize_activations(
    values: torch.Tensor,
    act_scales: torch.Tensor,
    act_zeros: torch.Tensor,
    bounds: torch.Tensor,
    activation_bits: int,
) -> torch.Tensor:
    """Fake-quantize reordered activations per cluster (oracle helper)."""

    activation_bits = _validate_bits(activation_bits, activation=True)
    if activation_bits == 16:
        return values
    if not isinstance(values, torch.Tensor) or not values.is_floating_point():
        raise TypeError("RPTQ activations must be a floating torch tensor.")
    widths = values.shape[-1]
    if int(bounds[-1]) != widths:
        raise ValueError(f"RPTQ activation width {widths} does not match bounds end {int(bounds[-1])}.")
    out = torch.empty_like(values)
    for index in range(len(bounds) - 1):
        start = int(bounds[index])
        stop = int(bounds[index + 1])
        segment = values[..., start:stop]
        codes = quantize_affine(
            segment,
            act_scales[index].to(device=values.device),
            act_zeros[index].to(device=values.device),
            activation_bits,
        )
        out[..., start:stop] = dequantize_affine(
            codes,
            act_scales[index].to(device=values.device),
            act_zeros[index].to(device=values.device),
        ).to(values.dtype)
    return out


__all__ = [
    "LAYOUT_ID",
    "LAYOUT_VERSION",
    "SUPPORTED_BITS",
    "SUPPORTED_ACTIVATION_BITS",
    "packed_bytes",
    "balanced_bounds",
    "payload_bytes",
    "stored_bpw",
    "fit_affine_params",
    "fit_affine_params_with_zero",
    "quantize_affine",
    "dequantize_affine",
    "pack_codes",
    "unpack_codes",
    "validate_rptq_tensors",
    "decode_weight",
    "quantize_dequantize_activations",
    "quantize_dequantize_activations_dynamic",
]
