# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed codec for GPTVQ (layout ``gptvq-d2-v1``).

Each group covers ``group_rows`` output rows and ``group_columns`` input
columns. Input columns are paired into ``vector_size``-dimensional vectors,
each stored as an ``index_bits``-wide codebook index. Index bytes are ordered
by group, row within the group, then column pair, with the even vector in the
low nibble. Every group carries one INT8 codebook of ``16`` vectors (each of
dimension ``2``) and one FP32 symmetric scale.
"""

from __future__ import annotations

import torch


GPTVQ_LAYOUT_VERSION = "gptvq-d2-v1"
GPTVQ_GROUP_ROWS = 8
GPTVQ_GROUP_COLUMNS = 256
GPTVQ_GROUP_SIZE = 2048
GPTVQ_VECTOR_SIZE = 2
GPTVQ_INDEX_BITS = 4
GPTVQ_CODEBOOK_SIZE = 16
GPTVQ_CODEBOOK_BITS = 8
GPTVQ_GROUP_BYTES = 512
GPTVQ_CODEBOOK_BYTES = 32
GPTVQ_SCALE_BYTES = 4
# Bound each transient gather-index plane to about 2 MiB.  CPU uses INT64
# indices, where Torch's gather kernel is faster; accelerators use INT32.
_DECODE_INDEX_BYTES = 2 << 20
# CPU keeps both chunk planes at 2 MiB; accelerators trade a 1 MiB larger
# gathered-value plane for fewer gather launches per layer.
_DECODE_VALUE_BYTES_CPU = 2 << 20
_DECODE_VALUE_BYTES_ACCEL = 3 << 20

__all__ = [
    "GPTVQ_LAYOUT_VERSION",
    "GPTVQ_GROUP_ROWS",
    "GPTVQ_GROUP_COLUMNS",
    "GPTVQ_GROUP_SIZE",
    "GPTVQ_VECTOR_SIZE",
    "GPTVQ_INDEX_BITS",
    "GPTVQ_CODEBOOK_SIZE",
    "GPTVQ_CODEBOOK_BITS",
    "GPTVQ_GROUP_BYTES",
    "GPTVQ_CODEBOOK_BYTES",
    "GPTVQ_SCALE_BYTES",
    "gptvq_group_count",
    "validate_gptvq_dims",
    "gptvq_group_bytes",
    "gptvq_payload_bytes",
    "gptvq_stored_bpw",
    "pack_gptvq_indices",
    "unpack_gptvq_indices",
    "quantize_gptvq_codebook",
    "decode_gptvq_codebook",
    "decode_gptvq_weight",
    "validate_gptvq_tensors",
]


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"GPTVQ {name} must be a positive integer, got {value!r}.")
    return int(value)


def _validate_layout_args(
    group_rows: int,
    group_columns: int,
    vector_size: int,
    index_bits: int,
) -> tuple[int, int, int, int]:
    group_rows = _positive_int(group_rows, "group_rows")
    group_columns = _positive_int(group_columns, "group_columns")
    vector_size = _positive_int(vector_size, "vector_size")
    index_bits = _positive_int(index_bits, "index_bits")
    if vector_size != GPTVQ_VECTOR_SIZE:
        raise ValueError(
            f"GPTVQ v1 supports vector_size={GPTVQ_VECTOR_SIZE}, got {vector_size}."
        )
    if index_bits != GPTVQ_INDEX_BITS:
        raise ValueError(
            f"GPTVQ v1 supports index_bits={GPTVQ_INDEX_BITS}, got {index_bits}."
        )
    if group_rows * group_columns != GPTVQ_GROUP_SIZE:
        raise ValueError(
            f"GPTVQ v1 requires group_rows * group_columns == {GPTVQ_GROUP_SIZE}, "
            f"got {group_rows} * {group_columns} = {group_rows * group_columns}."
        )
    if group_columns % vector_size != 0:
        raise ValueError(
            f"GPTVQ group_columns={group_columns} must be divisible by "
            f"vector_size={vector_size}."
        )
    return group_rows, group_columns, vector_size, index_bits


def gptvq_group_count(
    out_features: int,
    in_features: int,
    *,
    group_rows: int = GPTVQ_GROUP_ROWS,
    group_columns: int = GPTVQ_GROUP_COLUMNS,
) -> int:
    """Return the number of weight groups in an ``[out, in]`` projection."""

    out_features = _positive_int(out_features, "out_features")
    in_features = _positive_int(in_features, "in_features")
    group_rows = _positive_int(group_rows, "group_rows")
    group_columns = _positive_int(group_columns, "group_columns")
    if out_features % group_rows != 0:
        raise ValueError(
            f"GPTVQ out_features={out_features} must be divisible by "
            f"group_rows={group_rows}."
        )
    if in_features % group_columns != 0:
        raise ValueError(
            f"GPTVQ in_features={in_features} must be divisible by "
            f"group_columns={group_columns}."
        )
    return (out_features // group_rows) * (in_features // group_columns)


def validate_gptvq_dims(
    out_features: int,
    in_features: int,
    *,
    group_rows: int = GPTVQ_GROUP_ROWS,
    group_columns: int = GPTVQ_GROUP_COLUMNS,
    vector_size: int = GPTVQ_VECTOR_SIZE,
    index_bits: int = GPTVQ_INDEX_BITS,
) -> int:
    """Validate the v1 shape geometry and return the group count."""

    group_rows, group_columns, vector_size, index_bits = _validate_layout_args(
        group_rows, group_columns, vector_size, index_bits
    )
    return gptvq_group_count(
        out_features,
        in_features,
        group_rows=group_rows,
        group_columns=group_columns,
    )


def gptvq_group_bytes(
    group_rows: int = GPTVQ_GROUP_ROWS,
    group_columns: int = GPTVQ_GROUP_COLUMNS,
    vector_size: int = GPTVQ_VECTOR_SIZE,
    index_bits: int = GPTVQ_INDEX_BITS,
) -> int:
    """Packed index bytes in one group (``512`` for the v1 layout)."""

    group_rows, group_columns, vector_size, index_bits = _validate_layout_args(
        group_rows, group_columns, vector_size, index_bits
    )
    vectors = group_rows * (group_columns // vector_size)
    bits = vectors * index_bits
    if bits % 8 != 0:
        raise ValueError(f"GPTVQ group index bits ({bits}) must be byte-aligned.")
    return bits // 8


def gptvq_payload_bytes(
    out_features: int,
    in_features: int,
    *,
    group_rows: int = GPTVQ_GROUP_ROWS,
    group_columns: int = GPTVQ_GROUP_COLUMNS,
    vector_size: int = GPTVQ_VECTOR_SIZE,
    index_bits: int = GPTVQ_INDEX_BITS,
) -> int:
    """Physical payload bytes for one projection, excluding bias."""

    groups = validate_gptvq_dims(
        out_features,
        in_features,
        group_rows=group_rows,
        group_columns=group_columns,
        vector_size=vector_size,
        index_bits=index_bits,
    )
    group_bytes = gptvq_group_bytes(
        group_rows=group_rows,
        group_columns=group_columns,
        vector_size=vector_size,
        index_bits=index_bits,
    )
    return groups * (group_bytes + GPTVQ_CODEBOOK_BYTES + GPTVQ_SCALE_BYTES)


def gptvq_stored_bpw(
    out_features: int,
    in_features: int,
    *,
    group_rows: int = GPTVQ_GROUP_ROWS,
    group_columns: int = GPTVQ_GROUP_COLUMNS,
    vector_size: int = GPTVQ_VECTOR_SIZE,
    index_bits: int = GPTVQ_INDEX_BITS,
) -> float:
    """Stored bits per source weight, including codebooks and scales."""

    out_features = _positive_int(out_features, "out_features")
    in_features = _positive_int(in_features, "in_features")
    payload = gptvq_payload_bytes(
        out_features,
        in_features,
        group_rows=group_rows,
        group_columns=group_columns,
        vector_size=vector_size,
        index_bits=index_bits,
    )
    return 8.0 * payload / (out_features * in_features)


def pack_gptvq_indices(indices: torch.Tensor) -> torch.Tensor:
    """Pack ``[groups, 8, 128]`` nibble indices into ``[groups, 512]`` bytes."""

    if not isinstance(indices, torch.Tensor):
        raise ValueError("GPTVQ indices must be a torch.Tensor.")
    if indices.ndim != 3:
        raise ValueError(
            "GPTVQ indices must have shape [groups, group_rows, vectors_per_row], "
            f"got shape {tuple(indices.shape)}."
        )
    groups, rows, vectors = indices.shape
    expected_vectors = GPTVQ_GROUP_COLUMNS // GPTVQ_VECTOR_SIZE
    if groups <= 0:
        raise ValueError("GPTVQ indices must have at least one group.")
    if rows != GPTVQ_GROUP_ROWS or vectors != expected_vectors:
        raise ValueError(
            f"GPTVQ indices must have shape [groups, {GPTVQ_GROUP_ROWS}, "
            f"{expected_vectors}], got {tuple(indices.shape)}."
        )
    if indices.dtype not in (
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise ValueError(
            f"GPTVQ indices must be an integer tensor, got {indices.dtype}."
        )
    limit = 1 << GPTVQ_INDEX_BITS
    minimum, maximum = torch.aminmax(indices)
    if bool((minimum < 0) | (maximum >= limit)):
        raise ValueError("GPTVQ index out of range [0, 15].")
    # Pack bounded group chunks so no full-size uint8 copy or intermediate
    # nibble plane coexists with the packed bytes.
    packed = torch.empty(
        (groups, GPTVQ_GROUP_BYTES), dtype=torch.uint8, device=indices.device
    )
    chunk_groups = max(1, (2 << 20) // max(1, rows * vectors))
    for start in range(0, groups, chunk_groups):
        stop = min(start + chunk_groups, groups)
        chunk = indices[start:stop]
        flat = chunk.to(torch.uint8)
        low = flat[..., 0::2]
        high = flat[..., 1::2]
        packed[start:stop] = (low | (high << 4)).reshape(
            stop - start, GPTVQ_GROUP_BYTES
        )
    return packed


def unpack_gptvq_indices(
    packed: torch.Tensor,
    *,
    group_rows: int = GPTVQ_GROUP_ROWS,
    group_columns: int = GPTVQ_GROUP_COLUMNS,
    vector_size: int = GPTVQ_VECTOR_SIZE,
    index_bits: int = GPTVQ_INDEX_BITS,
) -> torch.Tensor:
    """Unpack ``[groups, 512]`` bytes into ``int64`` indices ``[groups, 8, 128]``."""

    group_bytes = gptvq_group_bytes(
        group_rows=group_rows,
        group_columns=group_columns,
        vector_size=vector_size,
        index_bits=index_bits,
    )
    if not isinstance(packed, torch.Tensor):
        raise ValueError("GPTVQ packed indices must be a torch.Tensor.")
    if packed.dtype != torch.uint8:
        raise ValueError(
            f"GPTVQ packed indices must be uint8, got {packed.dtype}."
        )
    if packed.ndim != 2:
        raise ValueError(
            "GPTVQ packed indices must be two-dimensional, got shape "
            f"{tuple(packed.shape)}."
        )
    if packed.shape[0] <= 0 or packed.shape[1] != group_bytes:
        raise ValueError(
            f"GPTVQ packed indices must have shape [groups, {group_bytes}], "
            f"got {tuple(packed.shape)}."
        )
    vectors = group_columns // vector_size
    pairs_per_row = vectors // 2
    groups = packed.shape[0]
    view = packed.reshape(groups, group_rows, pairs_per_row)
    return _unpack_gptvq_indices_dtype(
        view,
        groups=groups,
        group_rows=group_rows,
        vectors=vectors,
        dtype=torch.int64,
    )


def _unpack_gptvq_indices_dtype(
    view: torch.Tensor,
    *,
    groups: int,
    group_rows: int,
    vectors: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Unpack nibble pairs into one preallocated index plane.

    Accelerators write through even/odd views so no temporary nibble planes
    are materialized; CPU keeps the vectorized byte operations.
    """

    unpacked = torch.empty(
        (groups, group_rows, vectors),
        dtype=dtype,
        device=view.device,
    )
    if view.device.type == "cpu":
        # CPU prefers vectorized byte ops over strided writes; the temporary
        # nibble planes are one chunk of the packed input.
        unpacked[..., 0::2] = view & 0x0F
        unpacked[..., 1::2] = (view >> 4) & 0x0F
    else:
        # Accelerators avoid the extra nibble-plane allocations and casts.
        low = unpacked[..., 0::2]
        low.copy_(view)
        low.bitwise_and_(0x0F)
        high = unpacked[..., 1::2]
        high.copy_(view)
        torch.bitwise_right_shift(high, 4, out=high)
    return unpacked


def _validate_codebook_tensors(
    table: torch.Tensor, scale: torch.Tensor
) -> tuple[int, int]:
    if not isinstance(table, torch.Tensor) or not isinstance(scale, torch.Tensor):
        raise ValueError("GPTVQ codebook table and scale must be torch.Tensors.")
    if table.ndim != 3:
        raise ValueError(
            "GPTVQ codebook table must have shape [groups, 16, 2], "
            f"got {tuple(table.shape)}."
        )
    groups = table.shape[0]
    if groups <= 0 or table.shape[1:] != (
        GPTVQ_CODEBOOK_SIZE,
        GPTVQ_VECTOR_SIZE,
    ):
        raise ValueError(
            "GPTVQ codebook table must have shape [groups, 16, 2], "
            f"got {tuple(table.shape)}."
        )
    if table.dtype != torch.int8:
        raise ValueError(
            f"GPTVQ codebook table must be int8, got {table.dtype}."
        )
    if scale.ndim != 1 or scale.shape[0] != groups:
        raise ValueError(
            f"GPTVQ codebook scale must have shape [{groups}], "
            f"got {tuple(scale.shape)}."
        )
    if scale.dtype != torch.float32:
        raise ValueError(
            f"GPTVQ codebook scale must be float32, got {scale.dtype}."
        )
    if not bool(torch.isfinite(scale).all()):
        raise ValueError("GPTVQ codebook scale contains non-finite values.")
    if bool((scale == 0).any()):
        raise ValueError("GPTVQ codebook scale must be nonzero.")
    decoded = table.to(torch.float32) * scale[:, None, None]
    if not bool(torch.isfinite(decoded).all()):
        raise ValueError("GPTVQ codebook decode overflows float32.")
    return int(groups), int(table.shape[1])


def quantize_gptvq_codebook(
    codebook: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize float codebooks ``[G, 16, 2]`` to INT8 tables and FP32 scales."""

    if not isinstance(codebook, torch.Tensor):
        raise ValueError("GPTVQ codebook must be a torch.Tensor.")
    if codebook.ndim != 3 or codebook.shape[0] <= 0:
        raise ValueError(
            "GPTVQ codebook must have shape [groups, 16, 2], "
            f"got {tuple(codebook.shape)}."
        )
    if codebook.shape[1:] != (GPTVQ_CODEBOOK_SIZE, GPTVQ_VECTOR_SIZE):
        raise ValueError(
            "GPTVQ codebook must have shape [groups, 16, 2], "
            f"got {tuple(codebook.shape)}."
        )
    if not codebook.is_floating_point():
        raise ValueError(
            f"GPTVQ codebook must be floating point, got {codebook.dtype}."
        )
    if not bool(torch.isfinite(codebook).all()):
        raise ValueError("GPTVQ codebook contains non-finite values.")
    work = codebook.to(torch.float32)
    if not bool(torch.isfinite(work).all()):
        raise ValueError("GPTVQ codebook overflows float32 storage.")
    orig_absmax = codebook.detach().abs().amax(dim=(-2, -1))
    work_absmax = work.detach().abs().amax(dim=(-2, -1))
    if bool(((orig_absmax > 0) & (work_absmax == 0)).any()):
        raise ValueError("GPTVQ codebook scale underflowed to zero.")
    zero = work_absmax == 0
    ones = torch.ones_like(work_absmax)
    alpha = torch.where(zero, ones, work_absmax / 127.0)
    if not bool(torch.isfinite(alpha).all()):
        raise ValueError("GPTVQ codebook scale is non-finite.")
    if bool(((~zero) & (alpha == 0)).any()):
        raise ValueError("GPTVQ codebook scale underflowed to zero.")
    scaled = work / alpha[:, None, None]
    if not bool(torch.isfinite(scaled).all()):
        raise ValueError("GPTVQ codebook normalization is non-finite.")
    rounded = torch.round(scaled)
    if not bool(torch.isfinite(rounded).all()):
        raise ValueError("GPTVQ codebook rounding is non-finite.")
    table = torch.clamp(rounded, -128.0, 127.0).to(torch.int8)
    decoded = table.to(torch.float32) * alpha[:, None, None]
    if not bool(torch.isfinite(decoded).all()):
        raise ValueError(
            "GPTVQ codebook decode overflows the stored representation."
        )
    return table, alpha.to(torch.float32)


def decode_gptvq_codebook(
    table: torch.Tensor,
    scale: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Decode stored codebooks to ``dtype`` with shape ``[G, 16, 2]``."""

    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"GPTVQ decode dtype must be float32 or float64, got {dtype}.")
    _validate_codebook_tensors(table, scale)
    return table.to(dtype) * scale.to(dtype)[:, None, None]


def validate_gptvq_tensors(
    packed: torch.Tensor,
    table: torch.Tensor,
    scale: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    group_rows: int = GPTVQ_GROUP_ROWS,
    group_columns: int = GPTVQ_GROUP_COLUMNS,
    vector_size: int = GPTVQ_VECTOR_SIZE,
    index_bits: int = GPTVQ_INDEX_BITS,
) -> None:
    """Validate stored GPTVQ tensors against a projection's shape."""

    groups = validate_gptvq_dims(
        out_features,
        in_features,
        group_rows=group_rows,
        group_columns=group_columns,
        vector_size=vector_size,
        index_bits=index_bits,
    )
    group_bytes = gptvq_group_bytes(
        group_rows=group_rows,
        group_columns=group_columns,
        vector_size=vector_size,
        index_bits=index_bits,
    )
    if not isinstance(packed, torch.Tensor):
        raise ValueError("GPTVQ packed indices must be a torch.Tensor.")
    if packed.dtype != torch.uint8:
        raise ValueError(
            f"GPTVQ packed indices must be uint8, got {packed.dtype}."
        )
    if packed.ndim != 2 or tuple(packed.shape) != (groups, group_bytes):
        raise ValueError(
            f"GPTVQ packed indices must have shape {(groups, group_bytes)}, "
            f"got {tuple(packed.shape)}."
        )
    table_groups, _ = _validate_codebook_tensors(table, scale)
    if table_groups != groups:
        raise ValueError(
            f"GPTVQ codebook has {table_groups} groups, expected {groups}."
        )


def decode_gptvq_weight(
    packed: torch.Tensor,
    table: torch.Tensor,
    scale: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    group_rows: int = GPTVQ_GROUP_ROWS,
    group_columns: int = GPTVQ_GROUP_COLUMNS,
    vector_size: int = GPTVQ_VECTOR_SIZE,
    index_bits: int = GPTVQ_INDEX_BITS,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Decode packed GPTVQ tensors into a dense ``[out, in]`` weight."""

    if dtype not in (torch.float32, torch.float64):
        raise ValueError(f"GPTVQ decode dtype must be float32 or float64, got {dtype}.")
    validate_gptvq_tensors(
        packed,
        table,
        scale,
        out_features=out_features,
        in_features=in_features,
        group_rows=group_rows,
        group_columns=group_columns,
        vector_size=vector_size,
        index_bits=index_bits,
    )
    # ``validate_gptvq_tensors`` above already checked the table and scale;
    # decode directly instead of repeating that validation a second time.
    decoded_table = table.to(dtype) * scale.to(dtype)[:, None, None]
    return _decode_gptvq_groups(
        packed,
        decoded_table,
        out_features=out_features,
        in_features=in_features,
        group_rows=group_rows,
        group_columns=group_columns,
        vector_size=vector_size,
        dtype=dtype,
    )


def _decode_gptvq_groups(
    packed: torch.Tensor,
    decoded_table: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    group_rows: int,
    group_columns: int,
    vector_size: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Decode already-validated packed groups with a prepared codebook."""

    row_blocks = out_features // group_rows
    col_blocks = in_features // group_columns
    vectors_per_row = group_columns // vector_size
    vectors = group_rows * vectors_per_row
    # Unpack and gather bounded row-block chunks directly into the output so
    # neither a full gather-index plane nor a second decoded-weight copy spans
    # the layer.  CPU uses INT64 indices; accelerators use INT32 indices,
    # which Torch's gather kernel accepts.  Each chunk bounds both the index
    # and gathered-value planes independently.
    cpu = packed.device.type == "cpu"
    index_dtype = torch.int64 if cpu else torch.int32
    index_bytes = vectors * (8 if cpu else 4)
    # Bound both the unpacked index plane and the gathered value plane: a
    # smaller index element must not double the decoded chunk scratch.
    value_bytes = vectors * vector_size * (8 if dtype == torch.float64 else 4)
    value_budget = (
        _DECODE_VALUE_BYTES_CPU if cpu else _DECODE_VALUE_BYTES_ACCEL
    )
    groups_per_chunk = max(
        1,
        min(
            _DECODE_INDEX_BYTES // index_bytes,
            value_budget // value_bytes,
        ),
    )
    row_blocks_per_chunk = max(1, groups_per_chunk // col_blocks)
    weight = torch.empty(
        (out_features, in_features), dtype=dtype, device=decoded_table.device
    )
    # [row_blocks, group_rows, colblocks, group_columns] is the same row-major
    # layout as [out_features, in_features]; copying a permuted block view
    # avoids materializing a second contiguous decoded plane.
    weight_view = weight.view(
        row_blocks, group_rows, col_blocks, group_columns
    )
    for row_block_start in range(0, row_blocks, row_blocks_per_chunk):
        row_block_stop = min(
            row_block_start + row_blocks_per_chunk, row_blocks
        )
        group_start = row_block_start * col_blocks
        group_stop = row_block_stop * col_blocks
        pairs_per_row = vectors_per_row // 2
        view = packed[group_start:group_stop].reshape(
            group_stop - group_start, group_rows, pairs_per_row
        )
        chunk_unpacked = _unpack_gptvq_indices_dtype(
            view,
            groups=group_stop - group_start,
            group_rows=group_rows,
            vectors=vectors_per_row,
            dtype=index_dtype,
        )
        flat_indices = chunk_unpacked.reshape(group_stop - group_start, vectors)
        gather_indices = flat_indices.unsqueeze(-1).expand(
            -1, -1, vector_size
        )
        values = torch.gather(
            decoded_table[group_start:group_stop], 1, gather_indices
        )
        values = values.reshape(
            group_stop - group_start, group_rows, group_columns
        )
        blocks = values.view(
            row_block_stop - row_block_start,
            col_blocks,
            group_rows,
            group_columns,
        )
        weight_view[row_block_start:row_block_stop].copy_(
            blocks.permute(0, 2, 1, 3)
        )
        del chunk_unpacked, flat_indices, gather_indices, values, blocks
    return weight
