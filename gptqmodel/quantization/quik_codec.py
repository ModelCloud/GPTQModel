# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed layout for QUIK mixed-precision weight and activation quantization.

The ``quik-v1`` payload stores a packed low-bit body for the quantized input
columns, full-precision weights for the selected outlier columns, one
symmetric row scale per output row, a static row sum for the activation
offset correction, and two int32 index tables describing the column
permutation.  All tensors are little-endian bit-packed.
"""

from __future__ import annotations

import math
from typing import Optional

import torch


LAYOUT_ID = "quik-v1"
LAYOUT_VERSION = 1
QUIK_LAYOUT_VERSION = LAYOUT_ID
QUIK_BITS = (4, 8)
QUIK_ACTIVATION_BITS = (4, 16)

_STORAGE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

# Bound validation scratch: each tile holds one small block of unpacked codes.
_ROWS_SUM_TILE_ROWS = 128

# Keep codec working planes bounded independently of the projection size.
# 4M values is 32 MiB in FP64 / INT64 and 16 MiB in FP32.
_CHUNK_VALUES = 1 << 22


def _chunk_rows(columns: int) -> int:
    return max(1, _CHUNK_VALUES // max(int(columns), 1))


def _validate_bits(bits) -> int:
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in QUIK_BITS:
        raise ValueError(f"QUIK bits must be one of {QUIK_BITS}, got {bits!r}.")
    return bits


def _validate_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"QUIK {name} must be a positive integer, got {value!r}.")
    return value


def _validate_nonnegative_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"QUIK {name} must be a non-negative integer, got {value!r}.")
    return value


def resolve_quik_column_options(kept_columns, keep_ratio, overrides):
    """Resolve count and ratio overrides for both quantization and reload."""

    if "kept_columns" in overrides:
        kept_columns = overrides["kept_columns"]
    elif "keep_ratio" in overrides:
        kept_columns = None
    return kept_columns, overrides.get("keep_ratio", keep_ratio)


def resolve_quik_kept_columns(in_features: int, kept_columns: Optional[int], keep_ratio: float) -> int:
    """Resolve one projection's tail width, rounding half up."""

    in_features = _validate_positive_int(in_features, "in_features")
    if kept_columns is None:
        if isinstance(keep_ratio, bool) or not isinstance(keep_ratio, (int, float)) or not 0.0 <= keep_ratio <= 1.0:
            raise ValueError("QUIK keep_ratio must be a finite number in [0, 1].")
        return math.floor(keep_ratio * in_features + 0.5)
    kept_columns = _validate_nonnegative_int(kept_columns, "kept_columns")
    if kept_columns > in_features:
        raise ValueError(f"QUIK kept_columns must lie in [0, {in_features}].")
    return kept_columns


def packed_words(columns: int, bits: int) -> int:
    """Number of int32 words per output row for ``columns`` codes."""

    columns = _validate_nonnegative_int(columns, "columns")
    bits = _validate_bits(bits)
    return (columns * bits + 31) // 32


def packed_bytes(columns: int, bits: int) -> int:
    return packed_words(columns, bits) * 4


def _signed_to_word(values: torch.Tensor, bits: int) -> torch.Tensor:
    mask = (1 << bits) - 1
    return values.to(torch.int64) & mask


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack signed ``[rows, columns]`` codes into little-endian int32 words."""

    bits = _validate_bits(bits)
    if not isinstance(codes, torch.Tensor) or codes.ndim != 2:
        raise ValueError("QUIK codes must be a two-dimensional tensor.")
    rows, columns = int(codes.shape[0]), int(codes.shape[1])
    if columns < 0:
        raise ValueError("QUIK codes cannot have negative columns.")
    if codes.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError("QUIK codes must be an integer tensor.")
    words_per_row = packed_words(columns, bits)
    if columns == 0:
        return torch.empty((rows, 0), dtype=torch.int32, device=codes.device)
    half = 1 << (bits - 1)
    per_word = 32 // bits
    padded_columns = words_per_row * per_word
    shifts = torch.arange(per_word, dtype=torch.int64, device=codes.device) * bits
    packed = torch.empty((rows, words_per_row), dtype=torch.int32, device=codes.device)
    chunk_rows = _chunk_rows(padded_columns)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        block_rows = stop - start
        block = codes[start:stop].to(torch.int64)
        if bool(((block < -half) | (block >= half)).any()):
            raise ValueError(f"QUIK code out of range for a {bits}-bit symmetric grid.")
        unsigned = _signed_to_word(block, bits)
        if padded_columns != columns:
            padded = torch.zeros((block_rows, padded_columns), dtype=torch.int64, device=codes.device)
            padded[:, :columns] = unsigned
            unsigned = padded
        fields = unsigned.reshape(block_rows, words_per_row, per_word)
        chunk = (fields << shifts).sum(dim=2)
        # Convert the unsigned 32-bit patterns to signed int32 without losing bits.
        packed[start:stop] = (chunk & 0xFFFFFFFF).to(torch.int32)
    return packed


def unpack_codes(qweight: torch.Tensor, rows: int, columns: int, bits: int) -> torch.Tensor:
    """Unpack little-endian int32 words into signed ``[rows, columns]`` codes."""

    bits = _validate_bits(bits)
    rows = _validate_nonnegative_int(rows, "rows")
    columns = _validate_positive_int(columns, "columns")
    _validate_packed_words(qweight, rows, columns, bits)
    return unpack_validated_codes(qweight, columns, bits, torch.int8)


def _validate_packed_words(qweight: torch.Tensor, rows: int, columns: int, bits: int) -> None:
    """Validate packed word count, dtype and unused tail bits."""

    if not isinstance(qweight, torch.Tensor) or qweight.ndim != 2:
        raise ValueError("QUIK qweight must be a two-dimensional tensor.")
    if qweight.dtype != torch.int32:
        raise ValueError("QUIK qweight must use torch.int32.")
    words = packed_words(columns, bits)
    if int(qweight.shape[0]) != rows or int(qweight.shape[1]) != words:
        raise ValueError("QUIK qweight shape does not match the packed word count.")

    total_bits = words * 32
    valid_bits = columns * bits
    if total_bits > valid_bits:
        # Bits above the valid payload in the final word must be zero.
        tail_start = valid_bits % 32
        if tail_start:
            tail_mask = ((1 << (32 - tail_start)) - 1) << tail_start
            if bool(((qweight[:, -1].to(torch.int64) & 0xFFFFFFFF & tail_mask) != 0).any()):
                raise ValueError("QUIK packed codes have non-zero padding bits.")


def unpack_validated_codes(qweight: torch.Tensor, columns: int, bits: int, dtype: torch.dtype) -> torch.Tensor:
    """Sign-extend the fields of an already validated int32 payload."""

    shifts = torch.arange(32 - bits, -1, -bits, dtype=torch.int32, device=qweight.device)
    rows = int(qweight.shape[0])
    chunk_rows = _chunk_rows(columns)
    if rows <= chunk_rows:
        # Moving each field's sign bit to bit 31 makes the arithmetic right
        # shift restore its signed value without first widening the packed
        # words.
        fields = qweight.unsqueeze(2) << shifts
        fields.bitwise_right_shift_(32 - bits)
        return fields.flatten(1)[:, :columns].to(
            dtype=dtype, memory_format=torch.contiguous_format
        )
    out = torch.empty((rows, columns), dtype=dtype, device=qweight.device)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        block = qweight[start:stop]
        # Moving each field's sign bit to bit 31 makes the arithmetic right
        # shift restore its signed value without first widening the packed
        # words.  Chunk rows so the INT32 field plane stays bounded when a
        # caller unpacks a whole layer instead of an output tile.
        fields = block.unsqueeze(2) << shifts
        fields.bitwise_right_shift_(32 - bits)
        out[start:stop].copy_(fields.flatten(1)[:, :columns])
    return out


def compute_row_scales(weights: torch.Tensor, bits: int, storage_dtype: torch.dtype) -> torch.Tensor:
    """Compute per-output symmetric scales and cast them to storage precision."""

    bits = _validate_bits(bits)
    if not isinstance(weights, torch.Tensor) or weights.ndim != 2:
        raise ValueError("QUIK weight scales require a two-dimensional tensor.")
    if storage_dtype not in _STORAGE_DTYPES:
        raise ValueError(f"QUIK storage dtype must be one of {_STORAGE_DTYPES}.")
    half = 1 << (bits - 1)
    denom = float(half - 1)
    floor = 1.0 / denom
    rows = int(weights.shape[0])
    stored = torch.empty((rows,), dtype=storage_dtype, device=weights.device)
    chunk_rows = _chunk_rows(int(weights.shape[1]))
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        block = weights[start:stop]
        if not bool(torch.isfinite(block).all()):
            raise ValueError("QUIK weights must be finite.")
        widened = block.to(torch.float64)
        # max(abs(x)) equals max(max(x), -min(x)) without an extra abs plane.
        maximum = widened.amax(dim=1)
        minimum = widened.amin(dim=1)
        del widened
        max_abs = torch.maximum(maximum.abs(), minimum.abs())
        scales = max_abs / denom
        scales = torch.where(max_abs == 0, torch.full_like(scales, floor), scales)
        stored[start:stop] = scales.to(storage_dtype)
    if not bool(torch.isfinite(stored).all()) or bool((stored <= 0).any()):
        raise ValueError("QUIK scale is not representable in the storage dtype.")
    return stored


def quantize_codes(
    weights: torch.Tensor,
    scales: torch.Tensor,
    bits: int,
    *,
    columns: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Round ``weights / scales`` to the symmetric grid using round-to-even."""

    bits = _validate_bits(bits)
    if not isinstance(weights, torch.Tensor) or weights.ndim != 2:
        raise ValueError("QUIK quantization requires a two-dimensional tensor.")
    if not isinstance(scales, torch.Tensor) or scales.ndim != 1:
        raise ValueError("QUIQ scales must be a one-dimensional tensor.")
    if int(scales.shape[0]) != int(weights.shape[0]):
        raise ValueError("QUIK scales must match the number of weight rows.")
    if not bool(torch.isfinite(scales).all()) or bool((scales <= 0).any()):
        raise ValueError("QUIK scales must be finite and positive.")
    column_index = None
    columns_count = int(weights.shape[1])
    if columns is not None:
        if not isinstance(columns, torch.Tensor) or columns.ndim != 1:
            raise ValueError("QUIK columns must be a one-dimensional index tensor.")
        column_index = columns.to(weights.device)
        columns_count = int(column_index.numel())
    half = 1 << (bits - 1)
    scale64 = scales.to(torch.float64)
    rows = int(weights.shape[0])
    codes = torch.empty((rows, columns_count), dtype=torch.int8, device=weights.device)
    chunk_rows = _chunk_rows(columns_count)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        block = weights[start:stop]
        if column_index is not None:
            block = block.index_select(1, column_index)
        quotient = block.to(dtype=torch.float64, copy=True)
        quotient.div_(scale64[start:stop].unsqueeze(1))
        quotient.round_().clamp_(-half, half - 1)
        codes[start:stop] = quotient.to(torch.int8)
    return codes


def reconstruct_from_codes(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Decode integer codes with per-row scales in FP64."""

    if not isinstance(codes, torch.Tensor) or codes.ndim != 2:
        raise ValueError("QUIQ codes must be a two-dimensional tensor.")
    if not isinstance(scales, torch.Tensor) or scales.ndim != 1:
        raise ValueError("QUIQ scales must be a one-dimensional tensor.")
    if int(scales.shape[0]) != int(codes.shape[0]):
        raise ValueError("QUIK scales must match the number of code rows.")
    return codes.to(torch.float64) * scales.to(torch.float64).unsqueeze(1)


def payload_bytes(
    in_features: int,
    out_features: int,
    bits: int,
    kept_columns: int,
    storage_bytes: int,
    *,
    activation_bits: int = 16,
    index_bytes: int = 4,
    bias_bytes: int = 0,
) -> int:
    """Saved payload bytes for one QUIK projection, excluding container headers."""

    in_features = _validate_positive_int(in_features, "in_features")
    out_features = _validate_positive_int(out_features, "out_features")
    bits = _validate_bits(bits)
    kept_columns = _validate_nonnegative_int(kept_columns, "kept_columns")
    if kept_columns > in_features:
        raise ValueError("QUIk kept columns cannot exceed in_features.")
    if storage_bytes not in (2, 4):
        raise ValueError("QUIK storage_bytes must be 2 or 4.")
    if activation_bits not in QUIK_ACTIVATION_BITS:
        raise ValueError(f"QUIK activation bits must be one of {QUIK_ACTIVATION_BITS}.")
    low_columns = in_features - kept_columns
    body = out_features * packed_bytes(low_columns, bits)
    kept = out_features * kept_columns * storage_bytes
    scales_and_rows = out_features * (storage_bytes + 4)
    indices = 2 * in_features * index_bytes
    return int(body + kept + scales_and_rows + indices + bias_bytes)


def stored_bpw(
    in_features: int,
    out_features: int,
    bits: int,
    kept_columns: int,
    storage_bytes: int,
    *,
    activation_bits: int = 16,
    index_bytes: int = 4,
    bias_bytes: int = 0,
) -> float:
    total = payload_bytes(
        in_features,
        out_features,
        bits,
        kept_columns,
        storage_bytes,
        activation_bits=activation_bits,
        index_bytes=index_bytes,
        bias_bytes=bias_bytes,
    )
    return 8.0 * total / float(in_features * out_features)


def _validate_permutation(perm: torch.Tensor, inv_perm: torch.Tensor, in_features: int) -> None:
    if not isinstance(perm, torch.Tensor) or perm.ndim != 1:
        raise ValueError("QUIM perm must be a one-dimensional tensor.")
    if not isinstance(inv_perm, torch.Tensor) or inv_perm.ndim != 1:
        raise ValueError("QUIM inv_perm must be a one-dimensional tensor.")
    if int(perm.numel()) != in_features or int(inv_perm.numel()) != in_features:
        raise ValueError("QUIM permutation length must match in_features.")
    if perm.dtype not in (torch.int32, torch.int64) or inv_perm.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("QUIM permutation tensors must be integer indices.")
    p = perm.to(torch.int64)
    inv = inv_perm.to(torch.int64)
    if not torch.equal(torch.sort(p, stable=True).values, torch.arange(in_features, device=p.device)):
        raise ValueError("QUIK perm must be a permutation of [0, in_features).")
    if not torch.equal(inv[p], torch.arange(in_features, device=p.device)):
        raise ValueError("QUIK inv_perm is not the inverse of perm.")
    if not torch.equal(p[inv], torch.arange(in_features, device=p.device)):
        raise ValueError("QUIK inv_perm is not the inverse of perm.")


def _validate_rows_sum(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    rows_sum: torch.Tensor,
    *,
    low_columns: int,
    out_features: int,
    bits: int,
) -> None:
    """Re-derive the activation row sums in bounded output-row tiles."""

    for start in range(0, out_features, _ROWS_SUM_TILE_ROWS):
        stop = min(start + _ROWS_SUM_TILE_ROWS, out_features)
        if low_columns:
            codes = unpack_validated_codes(qweight[start:stop], low_columns, bits, torch.int64)
            derived = codes.sum(dim=1).float() * scales[start:stop].float()
        else:
            derived = torch.zeros((stop - start,), dtype=torch.float32, device=rows_sum.device)
        expected = derived.to(rows_sum.dtype)
        actual = rows_sum[start:stop]
        if not torch.equal(expected, actual):
            mismatch = int((expected != actual).nonzero(as_tuple=False)[0, 0])
            raise ValueError(f"QUIK rows_sum row {start + mismatch} does not match codes and scales.")


def validate_quik_tensors(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    kept_weight: torch.Tensor,
    perm: torch.Tensor,
    inv_perm: torch.Tensor,
    rows_sum: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
    bits: int,
    kept_columns: int,
) -> None:
    """Validate all persisted QUIK tensors before decode or pack."""

    in_features = _validate_positive_int(in_features, "in_features")
    out_features = _validate_positive_int(out_features, "out_features")
    bits = _validate_bits(bits)
    kept_columns = _validate_nonnegative_int(kept_columns, "kept_columns")
    if kept_columns > in_features:
        raise ValueError("QUI kept columns cannot exceed in_features.")
    low_columns = in_features - kept_columns
    if not isinstance(qweight, torch.Tensor) or qweight.ndim != 2:
        raise ValueError("QUIM qweight must be a two-dimensional tensor.")
    if qweight.dtype != torch.int32:
        raise ValueError("QUIM qweight must use torch.int32.")
    if tuple(qweight.shape) != (out_features, packed_words(low_columns, bits)):
        raise ValueError("QUIM qweight shape does not match the packed word count.")
    if not isinstance(scales, torch.Tensor) or scales.ndim != 1:
        raise ValueError("QUIM scales must be a one-dimensional tensor.")
    if scales.dtype not in _STORAGE_DTYPES:
        raise ValueError("QUIM scales use an unsupported storage dtype.")
    if tuple(scales.shape) != (out_features,):
        raise ValueError("QUIM scales shape must match out_features.")
    if not bool(torch.isfinite(scales).all()) or bool((scales <= 0).any()):
        raise ValueError("QUIM scales must be finite and positive.")
    if not isinstance(kept_weight, torch.Tensor) or kept_weight.ndim != 2:
        raise ValueError("QUI kept_weight must be a two-dimensional tensor.")
    if kept_weight.dtype not in _STORAGE_DTYPES:
        raise ValueError("QUI kept_weight uses an unsupported storage dtype.")
    if tuple(kept_weight.shape) != (out_features, kept_columns):
        raise ValueError("QUI kept_weight shape must be [out_features, kept_columns].")
    if not bool(torch.isfinite(kept_weight).all()):
        raise ValueError("QUI kept_weight must be finite.")
    if not isinstance(rows_sum, torch.Tensor) or rows_sum.ndim != 1:
        raise ValueError("QUI rows_sum must be a one-dimensional tensor.")
    if rows_sum.dtype not in _STORAGE_DTYPES:
        raise ValueError("QUI rows_sum uses an unsupported storage dtype.")
    if tuple(rows_sum.shape) != (out_features,):
        raise ValueError("QUI rows_sum shape must match out_features.")
    if not bool(torch.isfinite(rows_sum).all()):
        raise ValueError("QUI rows_sum must be finite.")
    _validate_permutation(perm, inv_perm, in_features)
    if low_columns:
        total_bits = packed_words(low_columns, bits) * 32
        valid_bits = low_columns * bits
        if total_bits > valid_bits and valid_bits % 32:
            mask = ((1 << (32 - valid_bits % 32)) - 1) << (valid_bits % 32)
            if bool(((qweight[:, -1].to(torch.int64) & 0xFFFFFFFF & mask) != 0).any()):
                raise ValueError("QUIK packed codes have non-zero padding bits.")
    _validate_rows_sum(
        qweight,
        scales,
        rows_sum,
        low_columns=low_columns,
        out_features=out_features,
        bits=bits,
    )


def decode_quik_rows(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    kept_weight: torch.Tensor,
    perm: torch.Tensor,
    inv_perm: torch.Tensor,
    *,
    start: int,
    stop: int,
    in_features: int,
    out_features: int,
    bits: int,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Decode output rows ``[start, stop)`` back into original input order."""

    del inv_perm
    kept_columns = int(kept_weight.shape[1])
    low_columns = in_features - kept_columns
    total_rows = stop - start
    device = qweight.device
    out = torch.empty((total_rows, in_features), dtype=dtype, device=device)
    # FP32 targets need no wider plane: every stored scale and kept weight is
    # representable exactly in FP32, and code * scale rounds once there just as
    # an FP64 product followed by a cast does.  Narrower outputs keep FP64 so
    # the final cast is a single rounding.
    fp32_exact_inputs = scales.dtype in _STORAGE_DTYPES and kept_weight.dtype in _STORAGE_DTYPES
    working_dtype = torch.float32 if dtype == torch.float32 and fp32_exact_inputs else torch.float64
    perm_long = perm.to(device=device, dtype=torch.int64)
    low_indices = perm_long[:low_columns]
    kept_indices = perm_long[low_columns:]
    qweight_slice = None
    if low_columns:
        bits = _validate_bits(bits)
        qweight_slice = qweight[start:stop]
        _validate_packed_words(qweight_slice, total_rows, low_columns, bits)
    if total_rows == 0:
        return out
    chunk_rows = _chunk_rows(in_features)
    for row_start in range(0, total_rows, chunk_rows):
        row_stop = min(row_start + chunk_rows, total_rows)
        count = row_stop - row_start
        if dtype == working_dtype:
            chunk_out = out[row_start:row_stop]
        else:
            chunk_out = torch.empty((count, in_features), dtype=working_dtype, device=device)
        if low_columns:
            codes = unpack_validated_codes(
                qweight_slice[row_start:row_stop],
                low_columns,
                bits,
                working_dtype,
            )
            row_scales = scales[start + row_start : start + row_stop]
            low = codes * row_scales.to(working_dtype).unsqueeze(1)
            chunk_out.scatter_(1, low_indices.unsqueeze(0).expand(count, -1), low)
        if kept_columns:
            kept = kept_weight[start + row_start : start + row_stop].to(working_dtype)
            chunk_out.scatter_(1, kept_indices.unsqueeze(0).expand(count, -1), kept)
        if dtype != working_dtype:
            out[row_start:row_stop] = chunk_out.to(dtype)
    return out


def decode_quik_weight(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    kept_weight: torch.Tensor,
    perm: torch.Tensor,
    inv_perm: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
    bits: int,
    dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    return decode_quik_rows(
        qweight,
        scales,
        kept_weight,
        perm,
        inv_perm,
        start=0,
        stop=out_features,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
        dtype=dtype,
    )


__all__ = [
    "LAYOUT_ID",
    "LAYOUT_VERSION",
    "QUIK_LAYOUT_VERSION",
    "QUIK_BITS",
    "QUIK_ACTIVATION_BITS",
    "compute_row_scales",
    "decode_quik_rows",
    "decode_quik_weight",
    "pack_codes",
    "packed_bytes",
    "packed_words",
    "payload_bytes",
    "quantize_codes",
    "reconstruct_from_codes",
    "stored_bpw",
    "unpack_codes",
    "validate_quik_tensors",
]
