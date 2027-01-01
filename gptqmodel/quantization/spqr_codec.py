# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room packed codec for the SpQR two-level sparse layout.

The layout stores:

* 3-bit first-level codes ``Q`` packed low-bit-first by output row;
* 6-bit second-level code pairs ``(S, Z)`` packed low-bit-first by row and
  input-column group;
* FP16 second-level affine parameters ``ss/zs`` for the first-level scale and
  ``sz/zz`` for the first-level zero point, one tile per row/column group;
* sparse FP16 outlier values in CSR form with INT32 row offsets and columns.

Outlier values are absolute weights: the dense code at an outlier position is
zero and the sparse value replaces the decoded dense value.
"""

from __future__ import annotations

import torch


SPQR_LAYOUT_VERSION = "spqr-v1"
SPQR_BITS = 3
SPQR_GROUP_SIZE = 16
SPQR_ROW_GROUP_SIZE = 16
SPQR_MAX_CODE = (1 << SPQR_BITS) - 1

__all__ = [
    "SPQR_BITS",
    "SPQR_GROUP_SIZE",
    "SPQR_LAYOUT_VERSION",
    "SPQR_MAX_CODE",
    "SPQR_ROW_GROUP_SIZE",
    "decode_spqr_rows",
    "decode_spqr_weight",
    "pack_codes",
    "pack_group_codes",
    "packed_bytes",
    "spqr_group_count",
    "spqr_payload_bytes",
    "spqr_row_group_count",
    "spqr_stored_bpw",
    "unpack_codes",
    "unpack_group_codes",
    "validate_spqr_tensors",
]


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"SpQR {name} must be a positive integer, got {value!r}.")
    return int(value)


def _nonnegative_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"SpQR {name} must be a non-negative integer, got {value!r}.")
    return int(value)


def packed_bytes(count: int, bits: int = SPQR_BITS) -> int:
    """Return bytes needed to store ``count`` low-bit-first codes."""

    count = _nonnegative_int(count, "count")
    bits = _positive_int(bits, "bits")
    return (count * bits + 7) // 8


def spqr_group_count(in_features: int, group_size: int = SPQR_GROUP_SIZE) -> int:
    in_features = _positive_int(in_features, "in_features")
    group_size = _positive_int(group_size, "group_size")
    return (in_features + group_size - 1) // group_size


def spqr_row_group_count(out_features: int, row_group_size: int = SPQR_ROW_GROUP_SIZE) -> int:
    out_features = _positive_int(out_features, "out_features")
    row_group_size = _positive_int(row_group_size, "row_group_size")
    return (out_features + row_group_size - 1) // row_group_size


def _validate_code_tensor(codes: torch.Tensor, bits: int, name: str) -> None:
    if not isinstance(codes, torch.Tensor):
        raise TypeError(f"SpQR {name} must be a torch.Tensor.")
    if codes.ndim != 2:
        raise ValueError(f"SpQR {name} must be two-dimensional, got shape {tuple(codes.shape)}.")
    if codes.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise ValueError(f"SpQR {name} must have an integer dtype, got {codes.dtype}.")
    limit = 1 << bits
    minimum, maximum = torch.aminmax(codes)
    if bool((minimum < 0) | (maximum >= limit)):
        raise ValueError(f"SpQR {name} values must be in [0, {limit - 1}], got min={int(minimum)} max={int(maximum)}.")


def pack_codes(codes: torch.Tensor, bits: int = SPQR_BITS) -> torch.Tensor:
    """Pack ``[rows, columns]`` codes low-bit-first into uint8 bytes."""

    bits = _positive_int(bits, "bits")
    if bits > 8:
        raise ValueError(f"SpQR bit width must not exceed 8, got {bits}.")
    _validate_code_tensor(codes, bits, "codes")
    rows, columns = (int(codes.shape[0]), int(codes.shape[1]))
    nbytes = packed_bytes(columns, bits)
    if rows == 0 or columns == 0:
        return torch.zeros((rows, nbytes), dtype=torch.uint8, device=codes.device)
    device = codes.device
    packed = torch.empty((rows, nbytes), dtype=torch.uint8, device=device)
    bits_per_row = columns * bits
    padded_bits = nbytes * 8
    # Pack bounded row chunks: each bit is written into its final byte
    # position directly, so no full-matrix int32/int64 scratch is needed.
    bit_budget = 1 << 21
    rows_per_chunk = max(1, bit_budget // max(1, padded_bits))
    weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=device)
    for row_start in range(0, rows, rows_per_chunk):
        row_stop = min(row_start + rows_per_chunk, rows)
        chunk = codes[row_start:row_stop].to(torch.uint8)
        padded = torch.zeros((row_stop - row_start, padded_bits), dtype=torch.uint8, device=device)
        for bit in range(bits):
            shift = torch.tensor(bit, dtype=torch.uint8)
            padded[:, bit:bits_per_row:bits] = (chunk >> shift) & 1
        byte_bits = padded.view(row_stop - row_start, nbytes, 8)
        packed[row_start:row_stop] = (byte_bits * weights).sum(dim=-1, dtype=torch.uint8)
    return packed


def unpack_codes(
    packed: torch.Tensor,
    rows: int,
    columns: int,
    bits: int = SPQR_BITS,
    dtype: torch.dtype = torch.int64,
) -> torch.Tensor:
    """Unpack low-bit-first uint8 bytes into ``[rows, columns]`` integer codes."""

    bits = _positive_int(bits, "bits")
    rows = _nonnegative_int(rows, "rows")
    columns = _nonnegative_int(columns, "columns")
    if dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise ValueError(f"SpQR unpack dtype must be an integer dtype, got {dtype}.")
    if not isinstance(packed, torch.Tensor) or packed.dtype != torch.uint8:
        raise ValueError("SpQR packed codes must be a uint8 torch.Tensor.")
    if packed.ndim != 2:
        raise ValueError(f"SpQR packed codes must be two-dimensional, got shape {tuple(packed.shape)}.")
    expected = packed_bytes(columns, bits)
    if tuple(packed.shape) != (rows, expected):
        raise ValueError(f"SpQR packed codes must have shape {(rows, expected)}, got {tuple(packed.shape)}.")
    if rows == 0 or columns == 0:
        return torch.empty((rows, columns), dtype=dtype, device=packed.device)
    device = packed.device
    result = torch.empty((rows, columns), dtype=dtype, device=device)
    element_budget = (1 << 20) if dtype == torch.uint8 else (1 << 18)
    chunk_rows = max(1, element_budget // max(1, columns))
    if bits <= 8:
        # A code of at most 8 bits starting at an arbitrary bit offset fits in
        # two adjacent bytes.  Gather both bytes, combine them in 16 bits, and
        # shift once per column: fewer kernels and less scratch than per-bit
        # planes.
        padded = torch.empty((rows, int(packed.shape[1]) + 1), dtype=torch.uint8, device=device)
        padded[:, : packed.shape[1]] = packed
        padded[:, -1] = 0
        positions = torch.arange(columns, device=device, dtype=torch.int64) * bits
        byte_index = positions // 8
        shift = (positions % 8).to(torch.int16)
        mask = (1 << bits) - 1
        for row_start in range(0, rows, chunk_rows):
            row_stop = min(row_start + chunk_rows, rows)
            chunk = padded[row_start:row_stop]
            low = chunk[:, byte_index].to(torch.int16)
            high = chunk[:, byte_index + 1].to(torch.int16)
            combined = low | (high << 8)
            codes = (combined >> shift) & mask
            result[row_start:row_stop] = codes.to(dtype)
        return result
    positions = torch.arange(columns, device=device, dtype=torch.int64) * bits
    bit_offsets = [
        (
            ((positions + bit) // 8),
            ((positions + bit) % 8).to(torch.uint8),
        )
        for bit in range(bits)
    ]
    one = torch.tensor(1, dtype=torch.uint8, device=device)
    for row_start in range(0, rows, chunk_rows):
        row_stop = min(row_start + chunk_rows, rows)
        chunk = packed[row_start:row_stop]
        acc = torch.zeros((row_stop - row_start, columns), dtype=torch.int64, device=device)
        for bit, (byte_index, shift) in enumerate(bit_offsets):
            plane = (chunk[:, byte_index] >> shift) & one
            acc |= plane.to(torch.int64) << bit
        result[row_start:row_stop] = acc
    return result


def pack_group_codes(s_codes: torch.Tensor, z_codes: torch.Tensor) -> torch.Tensor:
    """Pack ``S`` and ``Z`` code matrices into interleaved 3-bit pairs."""

    if not isinstance(s_codes, torch.Tensor) or not isinstance(z_codes, torch.Tensor):
        raise TypeError("SpQR group codes must be torch.Tensors.")
    if s_codes.ndim != 2 or z_codes.ndim != 2:
        raise ValueError("SpQR group codes must be two-dimensional.")
    if tuple(s_codes.shape) != tuple(z_codes.shape):
        raise ValueError(f"SpQR S/Z code shapes differ: {tuple(s_codes.shape)} vs {tuple(z_codes.shape)}.")
    _validate_code_tensor(s_codes, SPQR_BITS, "S codes")
    _validate_code_tensor(z_codes, SPQR_BITS, "Z codes")
    rows, groups = (int(s_codes.shape[0]), int(s_codes.shape[1]))
    interleaved = torch.stack((s_codes, z_codes), dim=-1).reshape(rows, groups * 2)
    return pack_codes(interleaved, bits=SPQR_BITS)


def unpack_group_codes(
    packed: torch.Tensor,
    out_features: int,
    groups: int,
    dtype: torch.dtype = torch.int64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack interleaved S/Z group codes into two ``[rows, groups]`` tensors."""

    rows = _positive_int(out_features, "out_features")
    groups = _nonnegative_int(groups, "groups")
    values = unpack_codes(packed, rows, groups * 2, bits=SPQR_BITS, dtype=dtype)
    pair = values.reshape(rows, groups, 2)
    return pair[..., 0].contiguous(), pair[..., 1].contiguous()


def spqr_payload_bytes(
    out_features: int,
    in_features: int,
    nnz: int,
    *,
    group_size: int = SPQR_GROUP_SIZE,
    row_group_size: int = SPQR_ROW_GROUP_SIZE,
) -> int:
    """Physical bytes of one SpQR projection excluding bias and headers."""

    out_features = _positive_int(out_features, "out_features")
    in_features = _positive_int(in_features, "in_features")
    nnz = _nonnegative_int(nnz, "nnz")
    groups = spqr_group_count(in_features, group_size)
    row_groups = spqr_row_group_count(out_features, row_group_size)
    return (
        out_features * packed_bytes(in_features, SPQR_BITS)
        + out_features * packed_bytes(2 * groups, SPQR_BITS)
        + 8 * row_groups * groups
        + 4 * (out_features + 1)
        + 4 * nnz
        + 2 * nnz
    )


def spqr_stored_bpw(
    out_features: int,
    in_features: int,
    nnz: int,
    *,
    group_size: int = SPQR_GROUP_SIZE,
    row_group_size: int = SPQR_ROW_GROUP_SIZE,
) -> float:
    """Stored bits per source weight, counting all payload bytes."""

    payload = spqr_payload_bytes(
        out_features,
        in_features,
        nnz,
        group_size=group_size,
        row_group_size=row_group_size,
    )
    return 8.0 * payload / (int(out_features) * int(in_features))


def _validate_padding(packed: torch.Tensor, count: int, bits: int, name: str) -> None:
    used = count * bits
    remainder = used % 8
    if remainder == 0 or packed.shape[1] == 0:
        return
    mask = (0xFF << remainder) & 0xFF
    if bool((packed[:, -1].to(torch.int32) & mask).any()):
        raise ValueError(f"SpQR {name} has non-zero padding bits.")


def validate_spqr_tensors(
    qweight: torch.Tensor,
    group_codes: torch.Tensor,
    ss: torch.Tensor,
    zs: torch.Tensor,
    sz: torch.Tensor,
    zz: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    vals: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    bits: int = SPQR_BITS,
    group_size: int = SPQR_GROUP_SIZE,
    row_group_size: int = SPQR_ROW_GROUP_SIZE,
) -> None:
    """Validate every persisted SpQR tensor before packing or inference."""

    out_features = _positive_int(out_features, "out_features")
    in_features = _positive_int(in_features, "in_features")
    bits = _positive_int(bits, "bits")
    if bits != SPQR_BITS:
        raise ValueError(f"SpQR v1 stores 3-bit codes, got bits={bits}.")
    groups = spqr_group_count(in_features, group_size)
    row_groups = spqr_row_group_count(out_features, row_group_size)
    expected = (
        ("qweight", qweight, (out_features, packed_bytes(in_features, bits)), torch.uint8),
        (
            "group_codes",
            group_codes,
            (out_features, packed_bytes(2 * groups, bits)),
            torch.uint8,
        ),
        ("ss", ss, (row_groups, groups), torch.float16),
        ("zs", zs, (row_groups, groups), torch.float16),
        ("sz", sz, (row_groups, groups), torch.float16),
        ("zz", zz, (row_groups, groups), torch.float16),
        ("rows", rows, (out_features + 1,), torch.int32),
        ("cols", cols, None, torch.int32),
        ("vals", vals, None, torch.float16),
    )
    for name, tensor, shape, dtype in expected:
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"SpQR {name} must be a torch.Tensor.")
        if tensor.dtype != dtype:
            raise ValueError(f"SpQR {name} must have dtype {dtype}, got {tensor.dtype}.")
        if shape is not None and tuple(tensor.shape) != shape:
            raise ValueError(f"SpQR {name} must have shape {shape}, got {tuple(tensor.shape)}.")
    if cols.ndim != 1 or vals.ndim != 1 or cols.shape != vals.shape:
        raise ValueError(
            "SpQR cols and vals must be equal-length one-dimensional tensors, got "
            f"{tuple(cols.shape)} and {tuple(vals.shape)}."
        )
    for name, tensor in (
        ("ss", ss),
        ("zs", zs),
        ("sz", sz),
        ("zz", zz),
        ("vals", vals),
    ):
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"SpQR {name} must contain finite values.")
    if bool((ss <= 0).any()) or bool((sz <= 0).any()):
        raise ValueError("SpQR second-level scales ss and sz must be positive.")
    _validate_padding(qweight, in_features, bits, "qweight")
    _validate_padding(group_codes, 2 * groups, bits, "group_codes")
    if rows.ndim != 1 or int(rows[0]) != 0 or rows[-1].item() != cols.numel():
        raise ValueError("SpQR rows must start at 0 and end at the number of sparse entries.")
    if bool((rows[1:] < rows[:-1]).any()):
        raise ValueError("SpQR rows must be non-decreasing.")
    if cols.numel() > 0:
        if bool((cols < 0).any()) or bool((cols >= in_features).any()):
            raise ValueError("SpQR sparse column index is out of range.")
        # Strictly increasing column indices inside each row.
        lengths = rows[1:] - rows[:-1]
        nonempty = lengths > 0
        if bool(nonempty.any()):
            starts = rows[:-1][nonempty]
            ends = rows[1:][nonempty] - 1
            for start, end in zip(starts.tolist(), ends.tolist()):
                segment = cols[start : end + 1]
                if segment.numel() > 1 and bool((segment[1:] <= segment[:-1]).any()):
                    raise ValueError("SpQR sparse columns must be strictly sorted within each row.")


def decode_spqr_rows(
    qweight: torch.Tensor,
    group_codes: torch.Tensor,
    ss: torch.Tensor,
    zs: torch.Tensor,
    sz: torch.Tensor,
    zz: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    vals: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    group_size: int = SPQR_GROUP_SIZE,
    row_group_size: int = SPQR_ROW_GROUP_SIZE,
    row_start: int = 0,
    row_stop: int | None = None,
    dtype: torch.dtype = torch.float64,
    validate: bool = True,
) -> torch.Tensor:
    """Decode a bounded output-row slice ``[row_start:row_stop]``."""

    out_features = _positive_int(out_features, "out_features")
    in_features = _positive_int(in_features, "in_features")
    if row_stop is None:
        row_stop = out_features
    if row_start < 0 or row_stop > out_features or row_start > row_stop:
        raise ValueError(f"SpQR row range [{row_start}, {row_stop}) is outside [0, {out_features}].")
    if validate:
        validate_spqr_tensors(
            qweight,
            group_codes,
            ss,
            zs,
            sz,
            zz,
            rows,
            cols,
            vals,
            out_features=out_features,
            in_features=in_features,
            group_size=group_size,
            row_group_size=row_group_size,
        )
    device = qweight.device
    tile_rows = row_stop - row_start
    if tile_rows == 0:
        return torch.empty((0, in_features), dtype=dtype, device=device)
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    groups = spqr_group_count(in_features, group_size)
    q_codes = unpack_codes(
        qweight[row_start:row_stop],
        tile_rows,
        in_features,
        bits=SPQR_BITS,
        dtype=torch.uint8,
    )
    s_codes, z_codes = unpack_group_codes(
        group_codes[row_start:row_stop],
        tile_rows,
        groups,
        dtype=torch.uint8,
    )
    global_rows = torch.arange(row_start, row_stop, device=device, dtype=torch.int64)
    row_blocks = global_rows // int(row_group_size)
    ss_rows = ss[row_blocks].to(work_dtype)
    zs_rows = zs[row_blocks].to(work_dtype)
    sz_rows = sz[row_blocks].to(work_dtype)
    zz_rows = zz[row_blocks].to(work_dtype)
    scale = ss_rows * (s_codes.to(work_dtype) - zs_rows)
    zero = sz_rows * (z_codes.to(work_dtype) - zz_rows)
    padded_in = groups * int(group_size)
    if padded_in != in_features:
        decoded = torch.zeros((tile_rows, padded_in), dtype=work_dtype, device=device)
        decoded[:, :in_features].copy_(q_codes)
    else:
        decoded = q_codes.to(work_dtype)
    grouped = decoded.view(tile_rows, groups, int(group_size))
    grouped.sub_(zero.unsqueeze(-1))
    grouped.mul_(scale.unsqueeze(-1))
    del q_codes, s_codes, z_codes, scale, zero
    lo = int(rows[row_start].item())
    hi = int(rows[row_stop].item())
    if hi > lo:
        counts = rows[row_start + 1 : row_stop + 1] - rows[row_start:row_stop]
        local_rows = torch.repeat_interleave(
            torch.arange(tile_rows, device=device, dtype=torch.int64),
            counts.to(torch.int64),
        )
        decoded[local_rows, cols[lo:hi].to(torch.int64)] = vals[lo:hi].to(work_dtype)
    if padded_in != in_features:
        # Cast the logical slice directly into its compact destination. A
        # contiguous work-dtype copy would coexist with both full planes.
        if dtype != work_dtype:
            return decoded[:, :in_features].to(dtype=dtype, memory_format=torch.contiguous_format)
        decoded = decoded[:, :in_features].contiguous()
    return decoded.to(dtype)


def decode_spqr_weight(
    qweight: torch.Tensor,
    group_codes: torch.Tensor,
    ss: torch.Tensor,
    zs: torch.Tensor,
    sz: torch.Tensor,
    zz: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
    vals: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    group_size: int = SPQR_GROUP_SIZE,
    row_group_size: int = SPQR_ROW_GROUP_SIZE,
    dtype: torch.dtype = torch.float64,
    validate: bool = True,
) -> torch.Tensor:
    """Decode the full ``[out_features, in_features]`` dense weight."""

    return decode_spqr_rows(
        qweight,
        group_codes,
        ss,
        zs,
        sz,
        zz,
        rows,
        cols,
        vals,
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
        row_group_size=row_group_size,
        row_start=0,
        row_stop=out_features,
        dtype=dtype,
        validate=validate,
    )
