# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed codec for ReCast (layout ``recast-uniform-v1``).

The codec stores a uniform integer grid ``s * (K - z)`` with one scale and an
optional asymmetric zero point per input group.  Signed and asymmetric codes
use a continuous low-bit-first stream.  Ternary codes pack five base-3 trits
per byte, lowest digit first.  Signed mode can store the alternative zero
point ``z0 - 1`` without a direction bit by negating the scale and mirroring
the codes around ``M``.
"""

from __future__ import annotations

import math
from math import gcd

import torch


LAYOUT_ID = "recast-uniform-v1"
LAYOUT_VERSION = 1
SUPPORTED_BITS = (2, 3, 4)
RECAST_MODES = ("signed", "asymmetric", "ternary")
RECAST_LAYOUT_VERSION = LAYOUT_ID
RECAST_BITS = SUPPORTED_BITS

__all__ = [
    "LAYOUT_ID",
    "LAYOUT_VERSION",
    "SUPPORTED_BITS",
    "RECAST_MODES",
    "RECAST_LAYOUT_VERSION",
    "RECAST_BITS",
    "recast_mode_for",
    "recast_group_count",
    "recast_packed_bytes",
    "recast_payload_bytes",
    "recast_stored_bpw",
    "pack_recast_codes",
    "unpack_recast_codes",
    "encode_recast_codes",
    "decode_recast_weight",
    "validate_recast_tensors",
    "canonical_to_signed_storage",
    "signed_storage_to_canonical",
]


def _validate_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"ReCast {name} must be a positive integer, got {value!r}.")
    return int(value)


def _validate_bits(bits) -> int:
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in SUPPORTED_BITS:
        raise ValueError(
            f"ReCast bits must be one of {SUPPORTED_BITS}, got {bits!r}."
        )
    return int(bits)


def _validate_mode(mode) -> str:
    if not isinstance(mode, str) or mode not in RECAST_MODES:
        raise ValueError(
            f"ReCast mode must be one of {RECAST_MODES}, got {mode!r}."
        )
    return mode


def _validate_mode_bits(mode, bits) -> tuple[str, int]:
    mode = _validate_mode(mode)
    bits = _validate_bits(bits)
    if mode == "ternary" and bits != 2:
        raise ValueError(f"ReCast ternary mode requires bits=2, got bits={bits}.")
    return mode, bits


def _validate_group_size(group_size) -> None:
    if group_size is None:
        return
    if isinstance(group_size, bool) or not isinstance(group_size, int):
        raise ValueError(
            f"ReCast group_size must be None, -1, or a positive integer, got {group_size!r}."
        )
    if group_size == 0 or group_size < -1:
        raise ValueError(
            f"ReCast group_size must be None, -1, or a positive integer, got {group_size!r}."
        )


def _effective_group_size(in_features: int, group_size) -> int:
    _validate_group_size(group_size)
    if group_size is None or group_size <= 0:
        return in_features
    return int(group_size)


def _fixed_zero(mode: str, bits: int) -> float:
    if mode == "signed":
        return float(1 << (bits - 1))
    if mode == "ternary":
        return 1.0
    return 0.0


def _max_code(bits: int) -> int:
    return (1 << bits) - 1


def recast_mode_for(*, sym: bool, ternary: bool, bits: int) -> str:
    """Resolve the storage mode from the public config flags."""

    if not isinstance(sym, bool) or not isinstance(ternary, bool):
        raise TypeError("ReCast sym and ternary must be booleans.")
    bits = _validate_bits(bits)
    if ternary:
        if not sym:
            raise ValueError("ReCast ternary mode requires sym=True.")
        if bits != 2:
            raise ValueError("ReCast ternary mode requires bits=2.")
        return "ternary"
    return "signed" if sym else "asymmetric"


def recast_group_count(in_features: int, group_size) -> int:
    """Number of input groups for one output row."""

    in_features = _validate_positive_int(in_features, "in_features")
    _validate_group_size(group_size)
    if group_size is None or group_size <= 0:
        return 1
    return math.ceil(in_features / int(group_size))


def recast_packed_bytes(in_features: int, bits: int, mode: str) -> int:
    """Packed code bytes for one output row."""

    in_features = _validate_positive_int(in_features, "in_features")
    mode, bits = _validate_mode_bits(mode, bits)
    if mode == "ternary":
        return (in_features + 4) // 5
    return (in_features * bits + 7) // 8


def recast_payload_bytes(
    out_features: int,
    in_features: int,
    group_size,
    bits: int,
    mode: str,
) -> int:
    """Physical payload bytes for one projection, including group metadata."""

    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    _validate_group_size(group_size)
    mode, bits = _validate_mode_bits(mode, bits)
    groups = recast_group_count(in_features, group_size)
    code_bytes = recast_packed_bytes(in_features, bits, mode)
    metadata_bytes = 4 * groups if mode == "asymmetric" else 2 * groups
    return out_features * (code_bytes + metadata_bytes)


def recast_stored_bpw(
    out_features: int,
    in_features: int,
    group_size,
    bits: int,
    mode: str,
) -> float:
    """Stored bits per source weight, including FP16 group metadata."""

    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    payload = recast_payload_bytes(
        out_features, in_features, group_size, bits, mode
    )
    return 8.0 * payload / (out_features * in_features)


def _validate_codes(codes: torch.Tensor, mode: str, bits: int) -> tuple[int, int]:
    if not isinstance(codes, torch.Tensor):
        raise ValueError("ReCast codes must be a torch.Tensor.")
    if codes.ndim != 2:
        raise ValueError("ReCast codes must be a two-dimensional tensor.")
    rows, columns = codes.shape
    if rows <= 0 or columns <= 0:
        raise ValueError("ReCast codes must have positive dimensions.")
    if codes.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise ValueError("ReCast codes must be an integer tensor.")
    limit = 3 if mode == "ternary" else (1 << bits)
    if bool(((codes < 0) | (codes >= limit)).any()):
        raise ValueError(
            f"ReCast code out of range for mode={mode!r}, bits={bits}."
        )
    return int(rows), int(columns)


def pack_recast_codes(
    codes: torch.Tensor, bits: int, mode: str
) -> torch.Tensor:
    """Pack integer codes ``[rows, columns]`` into ``uint8`` stream bytes."""

    mode, bits = _validate_mode_bits(mode, bits)
    rows, columns = _validate_codes(codes, mode, bits)
    device = codes.device
    values = codes.to(torch.int64)

    if mode == "ternary":
        chunks = math.ceil(columns / 5)
        padded_columns = chunks * 5
        padded = torch.zeros(
            (rows, padded_columns), dtype=torch.int64, device=device
        )
        padded[:, :columns] = values
        blocks = padded.view(rows, chunks, 5)
        packed = torch.zeros((rows, chunks), dtype=torch.int64, device=device)
        power = 1
        for index in range(5):
            packed = packed + blocks[:, :, index] * power
            power *= 3
        return packed.to(torch.uint8)

    codes_per_chunk = 8 // gcd(8, bits)
    bytes_per_chunk = bits * codes_per_chunk // 8
    chunks = math.ceil(columns / codes_per_chunk)
    padded_columns = chunks * codes_per_chunk
    if padded_columns != columns:
        padded = torch.zeros(
            (rows, padded_columns), dtype=torch.int64, device=device
        )
        padded[:, :columns] = values
    else:
        padded = values
    blocks = padded.view(rows, chunks, codes_per_chunk)
    words = torch.zeros((rows, chunks), dtype=torch.int64, device=device)
    for index in range(codes_per_chunk):
        words = words | (blocks[:, :, index] << (index * bits))
    full_bytes = chunks * bytes_per_chunk
    out = torch.empty((rows, chunks, bytes_per_chunk), dtype=torch.uint8, device=device)
    for byte_index in range(bytes_per_chunk):
        out[:, :, byte_index] = ((words >> (8 * byte_index)) & 0xFF).to(torch.uint8)
    flat = out.view(rows, full_bytes)
    return flat[:, : recast_packed_bytes(columns, bits, mode)]


def _validate_packed(packed: torch.Tensor, out_features: int, in_features: int, bits: int, mode: str) -> None:
    if not isinstance(packed, torch.Tensor):
        raise ValueError("ReCast packed codes must be a torch.Tensor.")
    if packed.dtype != torch.uint8:
        raise ValueError(f"ReCast packed codes must be uint8, got {packed.dtype}.")
    if packed.ndim != 2:
        raise ValueError(
            f"ReCast packed codes must have shape [rows, bytes], got {tuple(packed.shape)}."
        )
    expected = (out_features, recast_packed_bytes(in_features, bits, mode))
    if tuple(packed.shape) != expected:
        raise ValueError(
            f"ReCast packed codes must have shape {expected}, got {tuple(packed.shape)}."
        )


def _validate_code_values(
    packed: torch.Tensor, in_features: int, bits: int, mode: str, *, check_padding: bool
) -> None:
    if mode == "ternary":
        if bool((packed >= 243).any()):
            raise ValueError("ReCast ternary full byte must be below 243.")
        tail = in_features % 5
        if check_padding and tail:
            limit = 3**tail
            if bool((packed[:, -1] >= limit).any()):
                raise ValueError(f"ReCast ternary partial byte must be below {limit}.")
    elif check_padding:
        remainder_bits = (in_features * bits) % 8
        if remainder_bits and bool((packed[:, -1] >> remainder_bits).any()):
            raise ValueError("ReCast packed codes have non-zero padding bits.")


def unpack_recast_codes(
    packed: torch.Tensor,
    out_features: int,
    in_features: int,
    bits: int,
    mode: str,
    *,
    check_padding: bool = True,
) -> torch.Tensor:
    """Unpack ``uint8`` stream bytes into integer codes ``[rows, columns]``."""

    mode, bits = _validate_mode_bits(mode, bits)
    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    if not isinstance(check_padding, bool):
        raise TypeError("check_padding must be a bool.")
    _validate_packed(packed, out_features, in_features, bits, mode)
    _validate_code_values(packed, in_features, bits, mode, check_padding=check_padding)
    return _unpack_recast_codes(packed, out_features, in_features, bits, mode)


def _unpack_recast_codes(
    packed: torch.Tensor, out_features: int, in_features: int, bits: int, mode: str
) -> torch.Tensor:
    device = packed.device
    if mode == "ternary":
        chunks = math.ceil(in_features / 5)
        remainder = packed.to(torch.int64)
        digits = torch.empty((out_features, chunks, 5), dtype=torch.int64, device=device)
        for index in range(5):
            digits[:, :, index] = remainder % 3
            if index < 4:
                remainder = remainder // 3
        return digits.view(out_features, chunks * 5)[:, :in_features]

    codes_per_chunk = 8 // gcd(8, bits)
    bytes_per_chunk = bits * codes_per_chunk // 8
    chunks = math.ceil(in_features / codes_per_chunk)
    full_bytes = chunks * bytes_per_chunk
    expected = recast_packed_bytes(in_features, bits, mode)
    if full_bytes != expected:
        padded = torch.zeros(
            (out_features, full_bytes), dtype=torch.int64, device=device
        )
        padded[:, :expected] = packed.to(torch.int64)
    else:
        padded = packed.to(torch.int64)
    blocks = padded.view(out_features, chunks, bytes_per_chunk)
    words = torch.zeros((out_features, chunks), dtype=torch.int64, device=device)
    for byte_index in range(bytes_per_chunk):
        words = words | (blocks[:, :, byte_index] << (8 * byte_index))
    mask = (1 << bits) - 1
    codes = torch.empty(
        (out_features, chunks, codes_per_chunk), dtype=torch.int64
        , device=device
    )
    for index in range(codes_per_chunk):
        codes[:, :, index] = (words >> (index * bits)) & mask
    return codes.view(out_features, chunks * codes_per_chunk)[:, :in_features]


def _validate_grid_tensors(
    scales: torch.Tensor,
    zeros: torch.Tensor | None,
    rows: int,
    groups: int,
    bits: int,
    mode: str,
    *,
    strict_scale_dtype: bool = False,
    allow_signed_zeros: bool = False,
) -> None:
    if not isinstance(scales, torch.Tensor):
        raise ValueError("ReCast scales must be a torch.Tensor.")
    if tuple(scales.shape) != (rows, groups):
        raise ValueError(
            f"scales must have shape {(rows, groups)}, got {tuple(scales.shape)}."
        )
    allowed = (torch.float16,) if strict_scale_dtype else (torch.float16, torch.float32, torch.float64)
    allowed_name = "float16" if strict_scale_dtype else "float16/32/64"
    if scales.dtype not in allowed:
        raise ValueError(f"ReCast scales must be {allowed_name}, got {scales.dtype}.")
    if not bool(torch.isfinite(scales).all()):
        raise ValueError("ReCast scales contain non-finite values.")
    if mode == "signed":
        if bool((scales == 0).any()):
            raise ValueError("ReCast signed scales must be non-zero.")
        if zeros is not None:
            if not allow_signed_zeros:
                raise ValueError("ReCast signed storage must not carry zero points.")
            if not isinstance(zeros, torch.Tensor) or tuple(zeros.shape) != (rows, groups):
                raise ValueError(
                    f"zeros must have shape {(rows, groups)}, got {getattr(zeros, 'shape', None)}."
                )
            if zeros.dtype not in allowed or (
                strict_scale_dtype and zeros.dtype != torch.float16
            ):
                raise ValueError(f"ReCast zeros must be float16/32/64, got {zeros.dtype}.")
            if not bool(torch.isfinite(zeros).all()):
                raise ValueError("ReCast zeros contain non-finite values.")
            z0 = float(1 << (bits - 1))
            if not bool(((zeros == z0) | (zeros == z0 - 1)).all()):
                raise ValueError(
                    f"ReCast signed zeros must be {z0:g} or {z0 - 1:g}."
                )
        return
    if bool((scales <= 0).any()):
        raise ValueError("ReCast asymmetric and ternary scales must be positive.")
    if mode == "asymmetric":
        if zeros is None or not isinstance(zeros, torch.Tensor):
            raise ValueError("ReCast asymmetric storage requires zero points.")
        if tuple(zeros.shape) != (rows, groups):
            raise ValueError(
                f"zeros must have shape {(rows, groups)}, got {tuple(zeros.shape)}."
            )
        if zeros.dtype not in allowed or (strict_scale_dtype and zeros.dtype != torch.float16):
            raise ValueError(f"ReCast zeros must be float16/32/64, got {zeros.dtype}.")
        if not bool(torch.isfinite(zeros).all()):
            raise ValueError("ReCast zeros contain non-finite values.")
        max_code = float((1 << bits) - 1)
        if bool((zeros < 0).any()) or bool((zeros > max_code).any()):
            raise ValueError(f"ReCast asymmetric zeros must lie in [0, {max_code}].")
        return
    if zeros is not None:
        if not isinstance(zeros, torch.Tensor) or tuple(zeros.shape) != (rows, groups):
            raise ValueError("ReCast ternary zero points must have group shape.")
        if not bool((zeros == 1).all()):
            raise ValueError("ReCast ternary zero points must equal 1.")


def validate_recast_tensors(
    packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor | None,
    *,
    in_features: int,
    group_size,
    bits: int,
    mode: str,
    out_features: int | None = None,
    strict_scale_dtype: bool = False,
) -> None:
    """Validate shapes, ranges, finiteness, and stream padding."""

    mode, bits = _validate_mode_bits(mode, bits)
    in_features = _validate_positive_int(in_features, "in_features")
    _validate_group_size(group_size)
    if not isinstance(packed, torch.Tensor) or packed.ndim != 2:
        raise ValueError("ReCast packed codes must be a two-dimensional tensor.")
    rows = int(packed.shape[0])
    if out_features is not None and rows != out_features:
        raise ValueError(
            f"packed codes have {rows} rows, expected out_features={out_features}."
        )
    _validate_packed(packed, rows, in_features, bits, mode)
    groups = recast_group_count(in_features, group_size)
    _validate_grid_tensors(
        scales, zeros, rows, groups, bits, mode, strict_scale_dtype=strict_scale_dtype
    )
    _validate_code_values(packed, in_features, bits, mode, check_padding=True)


def encode_recast_codes(
    weight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor | None,
    *,
    group_size,
    bits: int,
    mode: str,
) -> torch.Tensor:
    """Encode weights onto a fixed grid using round-half-to-even."""

    mode, bits = _validate_mode_bits(mode, bits)
    _validate_group_size(group_size)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError("ReCast weight must be a two-dimensional tensor.")
    rows, columns = weight.shape
    if rows <= 0 or columns <= 0:
        raise ValueError("ReCast weight must have positive dimensions.")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("ReCast weight contains non-finite values.")
    groups = recast_group_count(columns, group_size)
    _validate_grid_tensors(
        scales, zeros, rows, groups, bits, mode, allow_signed_zeros=True
    )
    if mode == "asymmetric" and zeros is None:
        raise ValueError("ReCast asymmetric encoding requires zero points.")
    work = torch.float64 if torch.float64 in (weight.dtype, scales.dtype) else torch.float32
    w = weight.to(device=scales.device, dtype=work)
    s = scales.to(device=w.device, dtype=work)
    step = _effective_group_size(columns, group_size)
    group_of_col = torch.arange(columns, dtype=torch.int64, device=w.device) // step
    s_exp = s[:, group_of_col]
    if zeros is None:
        z_exp = torch.full_like(s_exp, _fixed_zero(mode, bits))
    else:
        z_exp = zeros.to(device=w.device, dtype=work)[:, group_of_col]
    max_code = 2 if mode == "ternary" else _max_code(bits)
    codes = torch.round(w / s_exp + z_exp).clamp(0, max_code).to(torch.int64)
    return codes


def decode_recast_weight(
    packed: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor | None,
    *,
    in_features: int,
    group_size,
    bits: int,
    mode: str,
    dtype: torch.dtype = torch.float32,
    out_features: int | None = None,
    validate: bool = True,
) -> torch.Tensor:
    """Decode packed codes into ``dtype`` weights ``[rows, in_features]``.

    ``validate=False`` skips the grid and packed-value checks for callers
    whose immutable packed buffers have already been validated.
    """

    mode, bits = _validate_mode_bits(mode, bits)
    if dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError(f"Unsupported ReCast decode dtype {dtype}.")
    if not isinstance(packed, torch.Tensor) or packed.ndim != 2:
        raise ValueError("ReCast packed codes must be a two-dimensional tensor.")
    rows = int(packed.shape[0])
    if out_features is not None and rows != out_features:
        raise ValueError(
            f"packed codes have {rows} rows, expected out_features={out_features}."
        )
    in_features = _validate_positive_int(in_features, "in_features")
    _validate_group_size(group_size)
    _validate_packed(packed, rows, in_features, bits, mode)
    if validate:
        groups = recast_group_count(in_features, group_size)
        _validate_grid_tensors(scales, zeros, rows, groups, bits, mode)
        _validate_code_values(packed, in_features, bits, mode, check_padding=True)
    if mode == "asymmetric" and zeros is None:
        raise ValueError("ReCast asymmetric decode requires zero points.")
    codes = _unpack_recast_codes(packed, rows, in_features, bits, mode).to(dtype)
    s = scales.to(device=packed.device, dtype=dtype)
    step = _effective_group_size(in_features, group_size)
    group_of_col = torch.arange(in_features, dtype=torch.int64, device=packed.device) // step
    s_exp = s[:, group_of_col]
    if zeros is None:
        z_exp = torch.full_like(s_exp, _fixed_zero(mode, bits))
    else:
        z_exp = zeros.to(device=packed.device, dtype=dtype)[:, group_of_col]
    return s_exp * (codes - z_exp)


def canonical_to_signed_storage(
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor | None,
    *,
    bits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror signed groups with zero ``z0 - 1`` into fixed-zero storage."""

    bits = _validate_bits(bits)
    if not isinstance(codes, torch.Tensor) or codes.ndim != 2:
        raise ValueError("ReCast codes must be a two-dimensional tensor.")
    rows, columns = codes.shape
    if rows <= 0 or columns <= 0:
        raise ValueError("ReCast codes must have positive dimensions.")
    if codes.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("ReCast codes must be an integer tensor.")
    max_code = _max_code(bits)
    if bool(((codes < 0) | (codes > max_code)).any()):
        raise ValueError("ReCast canonical code out of range.")
    if not isinstance(scales, torch.Tensor) or scales.ndim != 2 or scales.shape[0] != rows:
        raise ValueError("ReCast scales must have shape [rows, groups].")
    if scales.shape[1] <= 0 or columns % scales.shape[1] != 0:
        raise ValueError("ReCast columns must divide evenly across scale groups.")
    groups = scales.shape[1]
    group_width = columns // groups
    if zeros is None:
        zeros = torch.full(
            (rows, groups), float(1 << (bits - 1)), dtype=scales.dtype, device=scales.device
        )
    if tuple(zeros.shape) != (rows, groups):
        raise ValueError("ReCast zeros must match the scale group shape.")
    z0 = float(1 << (bits - 1))
    if not bool(((zeros == z0) | (zeros == z0 - 1)).all()):
        raise ValueError("ReCast signed zeros must be z0 or z0-1.")
    mirror_groups = zeros == (z0 - 1)
    group_of_col = torch.arange(columns, dtype=torch.int64, device=codes.device) // group_width
    mirror_cols = mirror_groups[:, group_of_col]
    stored_codes = torch.where(mirror_cols, max_code - codes.to(torch.int64), codes.to(torch.int64))
    sign = torch.where(mirror_groups, -torch.ones_like(scales), torch.ones_like(scales))
    stored_scales = scales * sign.to(dtype=scales.dtype)
    return stored_codes, stored_scales


def signed_storage_to_canonical(
    codes: torch.Tensor,
    scales: torch.Tensor,
    *,
    bits: int,
    group_size=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Recover canonical codes, positive scales, and zero points from storage."""

    bits = _validate_bits(bits)
    if not isinstance(codes, torch.Tensor) or codes.ndim != 2:
        raise ValueError("ReCast codes should be a two-dimensional tensor.")
    if not isinstance(scales, torch.Tensor) or scales.ndim != 2 or scales.shape[0] != codes.shape[0]:
        raise ValueError("ReCast scales must have shape [rows, groups].")
    rows, columns = codes.shape
    groups = scales.shape[1]
    if group_size is None:
        if groups != 1:
            raise ValueError("ReCast group_size is required for multiple groups.")
        group_width = columns
    else:
        _validate_group_size(group_size)
        expected = recast_group_count(columns, group_size)
        if groups != expected:
            raise ValueError("ReCast scale groups do not match group_size.")
        group_width = _effective_group_size(columns, group_size)
    max_code = _max_code(bits)
    if bool(((codes < 0) | (codes > max_code)).any()):
        raise ValueError("ReCast stored code out of range.")
    if bool((scales == 0).any()) or not bool(torch.isfinite(scales).all()):
        raise ValueError("ReCast stored scales must be finite and non-zero.")
    mirror_groups = scales < 0
    group_of_col = torch.arange(columns, dtype=torch.int64, device=codes.device) // group_width
    mirror_cols = mirror_groups[:, group_of_col]
    canonical_codes = torch.where(
        mirror_cols, max_code - codes.to(torch.int64), codes.to(torch.int64)
    )
    canonical_scales = scales.abs()
    z0 = float(1 << (bits - 1))
    zeros = torch.where(
        mirror_groups,
        torch.full_like(scales, z0 - 1),
        torch.full_like(scales, z0),
    )
    return canonical_codes, canonical_scales, zeros
