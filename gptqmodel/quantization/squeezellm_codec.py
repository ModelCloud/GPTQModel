# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room packed codec and CSR validation for SqueezeLLM (squeezellm-v1).

Each output row stores ``in_features`` codebook indices.  The row is padded to
a multiple of 32 codes with zero-valued tail codes, then concatenated into a
little-endian (low-bit-first) bitstream.  The bitstream is split into 32-bit
words and stored transposed as ``[packed_words, out_features]``.  Sparse FP32
residuals are stored in CSR form with ``out_features + 1`` row offsets.
"""

from __future__ import annotations

from typing import Optional

import torch


LAYOUT_ID = "squeezellm-v1"
SQUEEZELLM_LAYOUT_VERSION = LAYOUT_ID
SUPPORTED_BITS = (3, 4)
SQUEEZELLM_BITS = SUPPORTED_BITS
CODEBOOK_DTYPE = torch.float32
RESIDUAL_DTYPE = torch.float32
PACK_DTYPE = torch.int32

_CODE_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)
_DECODE_TILE_VALUES = 1 << 20
# Code values per row chunk in pack/unpack and validation.  Bounds the int64
# and bool temporaries while keeping the public packed output unchanged.
_PACK_TILE_VALUES = 1 << 22
_UNPACK_TILE_VALUES = 1 << 20


def _validate_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"SqueezeLLM {name} must be a positive integer, got {value!r}.")
    return value


def _validate_nonnegative_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"SqueezeLLM {name} must be a non-negative integer, got {value!r}.")
    return value


def validate_bits(bits) -> int:
    """Validate and return a supported SqueezeLLM code width."""

    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in SUPPORTED_BITS:
        raise ValueError(f"SqueezeLLM bits must be one of {SUPPORTED_BITS}, got {bits!r}.")
    return bits


def padded_in_features(in_features) -> int:
    """Round a positive input width up to the next multiple of 32 codes."""

    in_features = _validate_positive_int(in_features, "in_features")
    return ((in_features + 31) // 32) * 32


def packed_words(in_features, bits) -> int:
    """Number of int32 words per output row in the ``squeezellm-v1`` layout."""

    in_features = _validate_positive_int(in_features, "in_features")
    bits = validate_bits(bits)
    return bits * padded_in_features(in_features) // 32


def validate_codes(codes, out_features, in_features, bits) -> None:
    """Validate a ``[out_features, in_features]`` integer code matrix."""

    bits = validate_bits(bits)
    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    if not isinstance(codes, torch.Tensor):
        raise TypeError("SqueezeLLM codes must be a torch.Tensor.")
    if codes.dtype not in _CODE_DTYPES:
        raise TypeError(f"SqueezeLLM codes must have an integer dtype, got {codes.dtype}.")
    if codes.ndim != 2:
        raise ValueError(f"SqueezeLLM codes must be two-dimensional, got shape {tuple(codes.shape)}.")
    if tuple(codes.shape) != (out_features, in_features):
        raise ValueError(f"SqueezeLLM codes must have shape {(out_features, in_features)}, got {tuple(codes.shape)}.")
    limit = 1 << bits
    chunk_rows = max(1, min(out_features, _PACK_TILE_VALUES // max(1, in_features)))
    for start in range(0, out_features, chunk_rows):
        chunk = codes[start : min(start + chunk_rows, out_features)]
        if bool(((chunk < 0) | (chunk >= limit)).any()):
            raise ValueError(f"SqueezeLLM {bits}-bit codes must be in [0, {limit - 1}].")


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack ``[out_features, in_features]`` codes into int32 bit-pattern words."""

    bits = validate_bits(bits)
    if not isinstance(codes, torch.Tensor):
        raise TypeError("SqueezeLLM codes must be a torch.Tensor.")
    if codes.ndim != 2:
        raise ValueError(f"SqueezeLLM codes must be two-dimensional, got shape {tuple(codes.shape)}.")
    out_features, in_features = (int(codes.shape[0]), int(codes.shape[1]))
    validate_codes(codes, out_features, in_features, bits)

    padded = padded_in_features(in_features)
    blocks = padded // 32
    packed = torch.empty((blocks * bits, out_features), dtype=PACK_DTYPE, device=codes.device)
    chunk_rows = max(1, min(out_features, _PACK_TILE_VALUES // max(1, padded)))
    for start in range(0, out_features, chunk_rows):
        stop = min(start + chunk_rows, out_features)
        rows = stop - start
        padded_codes = torch.zeros((rows, padded), dtype=torch.int64, device=codes.device)
        padded_codes[:, :in_features] = codes[start:stop]
        codes_blocks = padded_codes.reshape(rows, blocks, 32).permute(1, 0, 2)

        # A block of 32 codes occupies exactly ``bits`` 32-bit words.
        words = torch.zeros((blocks, bits, rows), dtype=torch.int64, device=codes.device)
        for index in range(32):
            value = codes_blocks[:, :, index]
            offset = index * bits
            word_index = offset // 32
            shift = offset % 32
            if shift + bits <= 32:
                words[:, word_index, :] |= value << shift
            else:
                words[:, word_index, :] |= (value << shift) & 0xFFFFFFFF
                words[:, word_index + 1, :] |= value >> (32 - shift)

        unsigned = words.reshape(blocks * bits, rows) & 0xFFFFFFFF
        signed = torch.where(
            unsigned >= 0x80000000,
            unsigned - 0x100000000,
            unsigned,
        )
        packed[:, start:stop] = signed.to(PACK_DTYPE)
    return packed


def unpack_codes(
    packed: torch.Tensor,
    out_features: int,
    in_features: int,
    bits: int,
) -> torch.Tensor:
    """Unpack int32 bit-pattern words into ``[out_features, in_features]`` codes."""

    bits = validate_bits(bits)
    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    if not isinstance(packed, torch.Tensor):
        raise TypeError("SqueezeLLM packed codes must be a torch.Tensor.")
    if packed.dtype != PACK_DTYPE:
        raise TypeError(f"SqueezeLLM packed codes must be int32, got {packed.dtype}.")
    expected_words = packed_words(in_features, bits)
    if packed.ndim != 2 or tuple(packed.shape) != (expected_words, out_features):
        raise ValueError(
            "SqueezeLLM packed codes must have shape "
            f"{(expected_words, out_features)}, "
            f"got {tuple(packed.shape) if isinstance(packed.shape, tuple) else packed.shape}."
        )

    padded = padded_in_features(in_features)
    blocks = padded // 32
    mask = (1 << bits) - 1
    codes = torch.empty((out_features, in_features), dtype=torch.int64, device=packed.device)
    chunk_rows = max(1, min(out_features, _UNPACK_TILE_VALUES // max(1, expected_words)))
    for start in range(0, out_features, chunk_rows):
        stop = min(start + chunk_rows, out_features)
        rows = stop - start
        unsigned = packed[:, start:stop].to(torch.int64) & 0xFFFFFFFF
        words = unsigned.reshape(blocks, bits, rows)
        for index in range(min(32, in_features)):
            offset = index * bits
            word_index = offset // 32
            shift = offset % 32
            if shift + bits <= 32:
                code = (words[:, word_index, :] >> shift) & mask
            else:
                code = (
                    (words[:, word_index, :] >> shift)
                    | (words[:, word_index + 1, :] << (32 - shift))
                ) & mask
            max_blocks = (in_features - 1 - index) // 32 + 1
            codes[start:stop, index::32] = code[:max_blocks].transpose(0, 1)
    return codes


def zero_center_indices(codebook: torch.Tensor) -> torch.Tensor:
    """Return each row's smallest-abs center index, ties choosing lowest index."""

    if not isinstance(codebook, torch.Tensor):
        raise TypeError("SqueezeLLM codebook must be a torch.Tensor.")
    if codebook.ndim != 2 or codebook.shape[0] <= 0 or codebook.shape[1] <= 0:
        raise ValueError(
            f"SqueezeLLM codebook must be a non-empty two-dimensional tensor, got shape {tuple(codebook.shape)}."
        )
    if not codebook.is_floating_point():
        raise TypeError("SqueezeLLM codebook must be a floating-point tensor.")
    if not bool(torch.isfinite(codebook).all()):
        raise ValueError("SqueezeLLM codebook contains non-finite values.")
    order = torch.argsort(codebook.abs(), dim=1, stable=True)
    return order[:, 0].to(torch.int64).contiguous()


def validate_squeezellm_tensors(
    packed: torch.Tensor,
    codebook: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    vals: torch.Tensor,
    in_features: int,
    out_features: int,
    bits: int,
) -> None:
    """Validate the persisted ``squeezellm-v1`` tensors of one projection."""

    bits = validate_bits(bits)
    in_features = _validate_positive_int(in_features, "in_features")
    out_features = _validate_positive_int(out_features, "out_features")
    expected_words = packed_words(in_features, bits)
    expected_centers = 1 << bits

    for name, tensor, dtype in (
        ("packed", packed, PACK_DTYPE),
        ("codebook", codebook, CODEBOOK_DTYPE),
        ("rows", rows, torch.int32),
        ("cols", cols, torch.int32),
        ("vals", vals, RESIDUAL_DTYPE),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"SqueezeLLM {name} must be a torch.Tensor.")
        if tensor.dtype != dtype:
            raise TypeError(f"SqueezeLLM {name} must have dtype {dtype}, got {tensor.dtype}.")

    if packed.ndim != 2 or tuple(packed.shape) != (expected_words, out_features):
        raise ValueError(
            "SqueezeLLM packed codes must have shape "
            f"{(expected_words, out_features)}, "
            f"got {tuple(packed.shape) if isinstance(packed.shape, tuple) else packed.shape}."
        )
    if codebook.ndim != 2 or tuple(codebook.shape) != (out_features, expected_centers):
        raise ValueError(
            "SqueezeLLM codebook must have shape "
            f"{(out_features, expected_centers)}, "
            f"got {tuple(codebook.shape) if isinstance(codebook.shape, tuple) else codebook.shape}."
        )
    if rows.ndim != 1 or tuple(rows.shape) != (out_features + 1,):
        raise ValueError(
            "SqueezeLLM rows must have shape "
            f"{(out_features + 1,)}, got {tuple(rows.shape) if isinstance(rows.shape, tuple) else rows.shape}."
        )
    if cols.ndim != 1:
        raise ValueError(
            "SqueezeLLM cols must be one-dimensional, "
            f"got shape {tuple(cols.shape) if isinstance(cols.shape, tuple) else cols.shape}."
        )
    if vals.ndim != 1 or vals.shape != cols.shape:
        raise ValueError(
            f"SqueezeLLM vals must have shape {tuple(cols.shape)}, "
            f"got {tuple(vals.shape) if isinstance(vals.shape, tuple) else vals.shape}."
        )

    device = packed.device
    for name, tensor in (
        ("packed", packed),
        ("codebook", codebook),
        ("rows", rows),
        ("cols", cols),
        ("vals", vals),
    ):
        if tensor.device != device:
            raise ValueError(f"SqueezeLLM {name} must be on the same device as packed codes.")

    if not bool(torch.isfinite(codebook).all()):
        raise ValueError("SqueezeLLM codebook contains non-finite values.")
    if not bool(torch.isfinite(vals).all()):
        raise ValueError("SqueezeLLM residual vals contain non-finite values.")

    nnz = int(cols.numel())
    if int(rows[0].item()) != 0:
        raise ValueError("SqueezeLLM rows must start at 0.")
    if bool((rows[1:] < rows[:-1]).any()):
        raise ValueError("SqueezeLLM rows must be nondecreasing.")
    if int(rows[-1].item()) != nnz:
        raise ValueError(f"SqueezeLLM rows[-1] must equal len(cols)={nnz}, got {int(rows[-1].item())}.")

    if nnz == 0:
        return
    if bool(((cols < 0) | (cols >= in_features)).any()):
        raise ValueError(f"SqueezeLLM cols must be in [0, {in_features}), got values outside that range.")
    if nnz > 1:
        non_increasing = cols[1:] <= cols[:-1]
        if bool(non_increasing.any()):
            boundaries = rows[1:-1]
            in_bounds = boundaries[(boundaries > 0) & (boundaries < nnz)]
            cross_row = torch.zeros(nnz - 1, dtype=torch.bool, device=cols.device)
            if in_bounds.numel() > 0:
                cross_row[in_bounds.to(torch.int64) - 1] = True
            if bool((non_increasing & ~cross_row).any()):
                raise ValueError("SqueezeLLM cols must be strictly increasing within each row.")


def _validate_row_bound(value, name: str, out_features: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"SqueezeLLM {name} must be an integer, got {value!r}.")
    if value < 0 or value > out_features:
        raise ValueError(f"SqueezeLLM {name}={value} is outside [0, {out_features}].")
    return value


def _decode_rows_validated(
    packed: torch.Tensor,
    codebook: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    vals: torch.Tensor,
    start: int,
    stop: int,
    in_features: int,
    bits: int,
    *,
    row_bounds: Optional[list[int]] = None,
) -> torch.Tensor:
    tile_rows = stop - start
    if tile_rows == 0:
        return torch.empty((0, in_features), dtype=RESIDUAL_DTYPE, device=packed.device)

    codes = unpack_codes(packed[:, start:stop], tile_rows, in_features, bits)
    decoded = torch.gather(codebook[start:stop], 1, codes)
    if vals.numel() == 0:
        return decoded
    if row_bounds is None:
        lo = int(rows[start].item())
        hi = int(rows[stop].item())
    else:
        lo = row_bounds[start]
        hi = row_bounds[stop]
    if hi > lo:
        counts = rows[start + 1 : stop + 1].to(torch.int64) - rows[start:stop].to(torch.int64)
        local_rows = torch.repeat_interleave(
            torch.arange(tile_rows, dtype=torch.int64, device=packed.device),
            counts,
            output_size=hi - lo,
        )
        cols_tile = cols[lo:hi].to(torch.int64)
        decoded = decoded.index_put((local_rows, cols_tile), vals[lo:hi], accumulate=True)
    return decoded


def decode_rows(
    packed: torch.Tensor,
    codebook: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    vals: torch.Tensor,
    start: int,
    stop: int,
    in_features: int,
    bits: int,
) -> torch.Tensor:
    """Decode output rows ``[start, stop)`` into an FP32 weight tile."""

    bits = validate_bits(bits)
    in_features = _validate_positive_int(in_features, "in_features")
    if not isinstance(codebook, torch.Tensor):
        raise TypeError("SqueezeLLM codebook must be a torch.Tensor.")
    if codebook.ndim != 2 or codebook.shape[0] <= 0:
        raise ValueError(f"SqueezeLLM codebook must be non-empty and two-dimensional, got {tuple(codebook.shape)}.")
    out_features = int(codebook.shape[0])
    validate_squeezellm_tensors(packed, codebook, rows, cols, vals, in_features, out_features, bits)
    start = _validate_row_bound(start, "start", out_features)
    stop = _validate_row_bound(stop, "stop", out_features)
    if start > stop:
        raise ValueError(f"SqueezeLLM start={start} must not exceed stop={stop}.")
    return _decode_rows_validated(packed, codebook, rows, cols, vals, start, stop, in_features, bits)


def decode_weight(
    packed: torch.Tensor,
    codebook: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    vals: torch.Tensor,
    out_features: int,
    in_features: int,
    bits: int,
    *,
    dtype: torch.dtype = RESIDUAL_DTYPE,
) -> torch.Tensor:
    """Decode FP32 tiles and cast only after applying their sparse residuals."""

    bits = validate_bits(bits)
    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    validate_squeezellm_tensors(
        packed,
        codebook,
        rows,
        cols,
        vals,
        in_features,
        out_features,
        bits,
    )
    decoded = torch.empty((out_features, in_features), dtype=dtype, device=packed.device)
    rows_per_tile = max(1, min(out_features, _DECODE_TILE_VALUES // max(1, in_features)))
    row_bounds = rows.tolist() if vals.numel() > 0 else None
    for start in range(0, out_features, rows_per_tile):
        stop = min(start + rows_per_tile, out_features)
        decoded[start:stop] = _decode_rows_validated(
            packed,
            codebook,
            rows,
            cols,
            vals,
            start,
            stop,
            in_features,
            bits,
            row_bounds=row_bounds,
        )
    return decoded


def payload_bytes(
    out_features: int,
    in_features: int,
    bits: int,
    nnz: int = 0,
    include_bias: bool = False,
) -> int:
    """Physical payload bytes: qweight, codebook, CSR metadata/residuals, bias."""

    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    bits = validate_bits(bits)
    nnz = _validate_nonnegative_int(nnz, "nnz")
    if not isinstance(include_bias, bool):
        raise ValueError(f"SqueezeLLM include_bias must be a bool, got {include_bias!r}.")
    words = packed_words(in_features, bits)
    centers = 1 << bits
    total = words * out_features * 4 + out_features * centers * 4 + (out_features + 1) * 4 + nnz * 4 + nnz * 4
    if include_bias:
        total += out_features * 4
    return total


def stored_bpw(
    out_features: int,
    in_features: int,
    bits: int,
    nnz: int = 0,
    include_bias: bool = False,
) -> float:
    """Stored bits per original weight including all owned payload fields."""

    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    payload = payload_bytes(out_features, in_features, bits, nnz=nnz, include_bias=include_bias)
    return 8.0 * payload / (out_features * in_features)


__all__ = [
    "LAYOUT_ID",
    "SQUEEZELLM_LAYOUT_VERSION",
    "SUPPORTED_BITS",
    "SQUEEZELLM_BITS",
    "CODEBOOK_DTYPE",
    "RESIDUAL_DTYPE",
    "PACK_DTYPE",
    "validate_bits",
    "padded_in_features",
    "packed_words",
    "pack_codes",
    "unpack_codes",
    "zero_center_indices",
    "validate_codes",
    "validate_squeezellm_tensors",
    "decode_rows",
    "decode_weight",
    "payload_bytes",
    "stored_bpw",
]
