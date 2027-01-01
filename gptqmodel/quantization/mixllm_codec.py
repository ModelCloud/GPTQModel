# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed layout for MixLLM output-channel mixed precision (``mixllm-v1``).

Each projection stores two disjoint row sets in original output-row order:
4-bit asymmetric group codes (``q = s * (code - zero)``) and 8-bit symmetric
group codes (``q = s * code``). Group size is 128 input features.
"""

from __future__ import annotations

import torch


LAYOUT_ID = "mixllm-v1"
MIXLLM_LAYOUT_VERSION = LAYOUT_ID
LOW_BITS = 4
HIGH_BITS = 8
SUPPORTED_LOW_BITS = (4,)
SUPPORTED_HIGH_BITS = (8,)
SUPPORTED_GROUP_SIZES = (128,)
_CHUNK_ELEMENTS = 4 << 20


def _validate_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"MixLLM {name} must be a positive integer, got {value!r}.")
    return value


def group_count(in_features: int, group_size: int = 128) -> int:
    in_features = _validate_int(in_features, "in_features")
    if group_size not in SUPPORTED_GROUP_SIZES:
        raise ValueError(f"MixLLM group_size must be one of {SUPPORTED_GROUP_SIZES}, got {group_size!r}.")
    if in_features % group_size != 0:
        raise ValueError(f"MixLLM in_features ({in_features}) must be divisible by group_size ({group_size}).")
    return in_features // group_size


def packed_w4_bytes(in_features: int) -> int:
    in_features = _validate_int(in_features, "in_features")
    if in_features % 2:
        raise ValueError("MixLLM W4 rows require an even in_features.")
    return in_features // 2


def packed_bytes(
    out_features: int,
    in_features: int,
    low_rows: int,
    high_rows: int,
    group_size: int = 128,
) -> int:
    """Physical payload bytes for one projection (codes, scales, zeros, indices)."""

    out_features = _validate_int(out_features, "out_features")
    in_features = _validate_int(in_features, "in_features")
    groups = group_count(in_features, group_size)
    low_rows = int(low_rows)
    high_rows = int(high_rows)
    if low_rows < 0 or high_rows < 0 or low_rows + high_rows != out_features:
        raise ValueError("MixLLM low_rows + high_rows must equal out_features and be non-negative.")
    low = low_rows * (packed_w4_bytes(in_features) + groups * (2 + 1) + 4)
    high = high_rows * (in_features + groups * 2 + 4)
    return low + high


def stored_bpw(
    out_features: int,
    in_features: int,
    low_rows: int,
    high_rows: int,
    group_size: int = 128,
) -> float:
    payload = packed_bytes(out_features, in_features, low_rows, high_rows, group_size)
    return 8.0 * payload / float(out_features * in_features)


def _validate_codes(codes: torch.Tensor, low: bool) -> torch.Tensor:
    if not isinstance(codes, torch.Tensor) or codes.ndim != 2:
        raise ValueError("MixLLM codes must be a two-dimensional tensor.")
    if codes.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("MixLLM codes must be an integer tensor.")
    if codes.shape[1] == 0:
        raise ValueError("MixLLM codes must have at least one column.")
    rows, columns = codes.shape
    limit = 1 << LOW_BITS if low else 128
    chunk_rows = max(1, _CHUNK_ELEMENTS // max(1, columns))
    for start in range(0, rows, chunk_rows):
        chunk = codes[start : min(start + chunk_rows, rows)]
        if low:
            if bool(((chunk < 0) | (chunk >= limit)).any()):
                raise ValueError("MixLLM 4-bit code out of range [0, 15].")
        else:
            if bool(((chunk < -127) | (chunk > 127)).any()):
                raise ValueError("MixLLM 8-bit code out of range [-127, 127].")
    return codes


def pack_w4_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack ``[rows, K]`` 4-bit codes into ``[rows, K/2]`` uint8 bytes."""

    codes = _validate_codes(codes, low=True)
    if codes.shape[1] % 2:
        raise ValueError("MixLLM W4 codes require an even column count.")
    rows, columns = codes.shape
    packed = torch.empty((rows, columns // 2), dtype=torch.uint8, device=codes.device)
    if rows == 0:
        return packed
    chunk_rows = max(1, _CHUNK_ELEMENTS // max(1, columns))
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        chunk = codes[start:stop].to(torch.uint8)
        out = packed[start:stop]
        out.copy_(chunk[:, 0::2])
        shifted = chunk[:, 1::2] << 4
        out.bitwise_or_(shifted)
        del shifted
    return packed


def unpack_w4_codes(packed: torch.Tensor, rows: int, columns: int) -> torch.Tensor:
    """Inverse of :func:`pack_w4_codes`."""

    if not isinstance(packed, torch.Tensor) or packed.ndim != 2:
        raise ValueError("MixLLM packed W4 codes must be a two-dimensional tensor.")
    if packed.dtype != torch.uint8:
        raise ValueError(f"MixLLM packed W4 codes must be uint8, got {packed.dtype}.")
    if columns % 2 or packed.shape != (rows, columns // 2):
        raise ValueError(f"MixLLM packed W4 codes must have shape {(rows, columns // 2)}, got {tuple(packed.shape)}.")
    out = torch.empty((rows, columns), dtype=torch.uint8, device=packed.device)
    out[:, 0::2] = packed
    out[:, 0::2].bitwise_and_(0x0F)
    out[:, 1::2] = packed
    out[:, 1::2].bitwise_right_shift_(4)
    return out


def decode_w4_codes(
    codes: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 128,
    *,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Decode 4-bit codes using stored FP16 scales/uint8 zeros."""

    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"MixLLM decode dtype must be float32 or float64, got {dtype}.")
    rows, columns = codes.shape
    groups = columns // group_size
    values = codes.to(dtype).view(rows, groups, group_size)
    values.sub_(zeros.to(dtype).unsqueeze(-1))
    values.mul_(scales.to(dtype).unsqueeze(-1))
    return values.view(rows, columns)


def decode_w8_codes(
    codes: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
    *,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"MixLLM decode dtype must be float32 or float64, got {dtype}.")
    rows, columns = codes.shape
    groups = columns // group_size
    values = codes.to(dtype).view(rows, groups, group_size)
    values.mul_(scales.to(dtype).unsqueeze(-1))
    return values.view(rows, columns)


def decode_codes(codes: torch.Tensor) -> torch.Tensor:
    """Validate a stored W8 code tensor and return it unchanged."""

    return _validate_codes(codes, low=False)


def validate_tensors(
    w4_codes: torch.Tensor,
    w4_scales: torch.Tensor,
    w4_zeros: torch.Tensor,
    w8_codes: torch.Tensor,
    w8_scales: torch.Tensor,
    w4_indices: torch.Tensor,
    w8_indices: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
    group_size: int = 128,
) -> None:
    groups = group_count(in_features, group_size)
    low = int(w4_indices.numel())
    high = int(w8_indices.numel())
    if low + high != out_features:
        raise ValueError("MixLLM row indices do not cover out_features.")
    if tuple(w4_codes.shape) != (low, in_features // 2):
        raise ValueError("MixLLM w4_codes shape mismatch.")
    if tuple(w8_codes.shape) != (high, in_features):
        raise ValueError("MixLLM w8_codes shape mismatch.")
    if tuple(w4_scales.shape) != (low, groups) or tuple(w4_zeros.shape) != (low, groups):
        raise ValueError("MixLLM W4 parameter shape mismatch.")
    if tuple(w8_scales.shape) != (high, groups):
        raise ValueError("MixLLM W8 scale shape mismatch.")
    if w4_codes.dtype != torch.uint8 or w8_codes.dtype != torch.int8:
        raise ValueError("MixLLM codes must be uint8/int8.")
    if w4_scales.dtype != torch.float16 or w8_scales.dtype != torch.float16:
        raise ValueError("MixLLM scales must be float16.")
    if w4_zeros.dtype != torch.uint8:
        raise ValueError("MixLLM zeros must be uint8.")
    if w4_indices.dtype != torch.int32 or w8_indices.dtype != torch.int32:
        raise ValueError("MixLLM indices must be int32.")
    if not bool(torch.isfinite(w4_scales).all()) or not bool(torch.isfinite(w8_scales).all()):
        raise ValueError("MixLLM scales contain non-finite values.")
    if bool((w4_scales <= 0).any()) or bool((w8_scales <= 0).any()):
        raise ValueError("MixLLM scales must be strictly positive.")
    if bool((w4_zeros > 15).any()):
        raise ValueError("MixLLM zeros must lie in [0, 15].")
    if bool((w8_codes < -127).any()):
        raise ValueError("MixLLM 8-bit codes must lie in [-127, 127].")
    if w4_indices.ndim != 1 or w8_indices.ndim != 1:
        raise ValueError("MixLLM row indices must be one-dimensional.")
    combined = torch.cat([w4_indices, w8_indices])
    expected = torch.arange(out_features, dtype=torch.int32, device=combined.device)
    if combined.numel() == 0 or not torch.equal(torch.sort(combined, stable=True).values, expected):
        raise ValueError("MixLLM row indices must be a permutation of [0, out_features).")
