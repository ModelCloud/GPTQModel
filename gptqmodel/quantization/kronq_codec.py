# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed affine codec for KronQ (layout ``kronq-v1``).

Codes are stored row-major over the input dimension, low-order code first:
``2``-bit codes pack four values per byte, ``4``-bit codes pack two.  The
input width must be divisible by the codes-per-byte count; padding would
change the physical layout and requires a new layout identifier.
"""

from __future__ import annotations

import math

import torch


LAYOUT_ID = "kronq-v1"
LAYOUT_VERSION = LAYOUT_ID
KRONQ_LAYOUT_VERSION = LAYOUT_ID
SUPPORTED_BITS = (2, 4)
KRONQ_BITS = SUPPORTED_BITS

# Finite scans work on bounded tiles so a full projection never materializes
# a full-size comparison plane.
_CODEC_CHUNK_VALUES = 1 << 18
_FINITE_CHUNK_VALUES = 1 << 22


def _validate_bits(bits) -> int:
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in SUPPORTED_BITS:
        raise ValueError(f"KronQ bits must be one of {SUPPORTED_BITS}, got {bits!r}.")
    return bits


def _validate_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"KronQ {name} must be a positive integer, got {value!r}.")
    return value


def _validate_group_size(group_size) -> None:
    if group_size is None:
        return
    if isinstance(group_size, bool) or not isinstance(group_size, int):
        raise ValueError(
            f"KronQ group_size must be None or an integer, got {group_size!r}."
        )
    if group_size <= 0 and group_size != -1:
        raise ValueError(
            f"KronQ group_size must be -1 or positive, got {group_size!r}."
        )


def _is_grouped(group_size) -> bool:
    _validate_group_size(group_size)
    return group_size is not None and group_size > 0


def codes_per_byte(bits: int) -> int:
    bits = _validate_bits(bits)
    return 8 // bits


def packed_bytes(in_features: int, bits: int) -> int:
    in_features = _validate_positive_int(in_features, "in_features")
    bits = _validate_bits(bits)
    per_byte = 8 // bits
    if in_features % per_byte:
        raise ValueError(
            f"KronQ {bits}-bit packing requires in_features divisible by {per_byte}, "
            f"got {in_features}."
        )
    return in_features // per_byte


def group_count(in_features: int, group_size) -> int:
    in_features = _validate_positive_int(in_features, "in_features")
    _validate_group_size(group_size)
    if group_size is None or group_size <= 0:
        return 1
    return math.ceil(in_features / group_size)


def payload_bytes(
    out_features: int,
    in_features: int,
    group_size,
    bits: int,
    *,
    include_bias: bool = False,
) -> int:
    """Physical payload bytes of one projection: codes plus metadata."""

    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    bits = _validate_bits(bits)
    groups = group_count(in_features, group_size)
    grouped = _is_grouped(group_size)
    total = out_features * packed_bytes(in_features, bits)
    total += 4 * out_features * groups  # FP16 scale + zero
    total += 2 * (in_features + out_features)  # FP16 multipliers
    if grouped:
        total += 4 * in_features  # int32 gid
    if include_bias:
        total += 4 * out_features  # FP32 bias
    return total


def stored_bpw(
    out_features: int,
    in_features: int,
    group_size,
    bits: int,
    *,
    include_bias: bool = False,
) -> float:
    """Stored bits per weight including packed codes and all metadata."""

    payload = payload_bytes(
        out_features, in_features, group_size, bits, include_bias=include_bias
    )
    return 8.0 * payload / (in_features * out_features)


def _validate_codes_tensor(codes: torch.Tensor, bits: int) -> tuple[int, int]:
    if not isinstance(codes, torch.Tensor):
        raise TypeError("KronQ codes must be a torch.Tensor.")
    if codes.ndim != 2:
        raise ValueError("KronQ codes must be a two-dimensional tensor.")
    rows, columns = codes.shape
    if rows <= 0 or columns <= 0:
        raise ValueError("KronQ codes must be non-empty.")
    if codes.dtype.is_floating_point or codes.dtype == torch.bool:
        raise TypeError("KronQ codes must be an integer tensor.")
    limit = 1 << bits
    code_min, code_max = torch.aminmax(codes)
    if int(code_min) < 0 or int(code_max) >= limit:
        raise ValueError(f"KronQ code out of range for {bits}-bit grid.")
    per_byte = 8 // bits
    if columns % per_byte:
        raise ValueError(
            f"KronQ {bits}-bit packing requires width divisible by {per_byte}, "
            f"got {columns}."
        )
    return int(rows), int(columns)


def pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack ``[rows, columns]`` integer codes into ``uint8`` stream bytes."""

    bits = _validate_bits(bits)
    rows, columns = _validate_codes_tensor(codes, bits)
    per_byte = 8 // bits
    blocks = codes.to(torch.uint8).view(rows, columns // per_byte, per_byte)
    packed = torch.zeros(
        (rows, columns // per_byte), dtype=torch.uint8, device=codes.device
    )
    for index in range(per_byte):
        packed |= blocks[:, :, index] << (index * bits)
    return packed


def unpack_codes(
    packed: torch.Tensor,
    out_features: int,
    in_features: int,
    bits: int,
) -> torch.Tensor:
    """Unpack ``uint8`` stream bytes into ``uint8`` codes ``[rows, columns]``."""

    bits = _validate_bits(bits)
    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    if not isinstance(packed, torch.Tensor):
        raise TypeError("KronQ packed codes must be a torch.Tensor.")
    if packed.dtype != torch.uint8:
        raise TypeError(f"KronQ packed codes must be uint8, got {packed.dtype}.")
    expected_bytes = packed_bytes(in_features, bits)
    if packed.ndim != 2 or tuple(packed.shape) != (out_features, expected_bytes):
        raise ValueError(
            f"KronQ packed codes must have shape {(out_features, expected_bytes)}, "
            f"got {tuple(packed.shape) if isinstance(packed.shape, tuple) else packed.shape}."
        )
    per_byte = 8 // bits
    mask = (1 << bits) - 1
    bytes_view = packed.unsqueeze(-1)
    shifts = torch.arange(per_byte, device=packed.device, dtype=torch.uint8) * bits
    codes = bytes_view >> shifts.view(1, 1, per_byte)
    codes &= mask
    return codes.reshape(out_features, in_features)


def _work_dtype(tensor: torch.Tensor) -> torch.dtype:
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def _all_finite_chunked(tensor: torch.Tensor) -> bool:
    """Check finiteness in bounded row slices instead of one comparison plane."""

    if tensor.numel() == 0:
        return True
    if tensor.ndim == 0:
        return bool(torch.isfinite(tensor))
    rows = int(tensor.shape[0])
    if rows <= 0:
        return True
    row_values = max(1, tensor.numel() // rows)
    chunk_rows = max(1, min(rows, _FINITE_CHUNK_VALUES // row_values))
    result = None
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        finite = torch.isfinite(tensor[start:stop]).all()
        result = finite if result is None else result & finite
    return bool(result)


def _validate_zero_points(
    zero: torch.Tensor, bits: int, used_groups: torch.Tensor | None = None
) -> None:
    max_code = (1 << bits) - 1
    bad_range = (zero < 0) | (zero > max_code)
    bad_round = zero != torch.round(zero)
    if used_groups is not None:
        mask = used_groups.unsqueeze(0).expand_as(zero)
        bad_range = bad_range & mask
        bad_round = bad_round & mask
    invalid = bad_range.any() | bad_round.any()
    if not bool(invalid):
        return
    if bool(bad_range.any()):
        raise ValueError(f"KronQ zero points must be in [0, {max_code}].")
    raise ValueError("KronQ zero points must be integer-valued.")


def _prepare_affine_params(
    scale: torch.Tensor,
    zero: torch.Tensor,
    rows: int,
    columns: int,
    bits: int,
    gid,
    group_size,
    device: torch.device,
):
    """Validate affine parameters and return compact column selection data.

    The returned tuple is ``(scale, zero, column_index, row_broadcast)``.
    ``row_broadcast`` marks per-row parameters of shape ``[rows]``; otherwise
    ``scale`` and ``zero`` hold ``[rows, groups]`` and ``column_index`` maps
    each input column to its group.  Keeping the stored grid compact avoids
    expanding two ``[rows, columns]`` planes before every decode or encode.
    """

    bits = _validate_bits(bits)
    if not isinstance(scale, torch.Tensor) or not isinstance(zero, torch.Tensor):
        raise TypeError("KronQ scale and zero must be torch.Tensors.")
    if scale.device != device or zero.device != device:
        raise ValueError("KronQ scale, zero and weight must share a device.")
    if not scale.is_floating_point() or not zero.is_floating_point():
        raise ValueError("KronQ affine parameters must be floating tensors.")
    if (
        scale.numel() <= _CODEC_CHUNK_VALUES
        and zero.numel() <= _CODEC_CHUNK_VALUES
    ):
        valid = (
            torch.isfinite(scale).all()
            & torch.isfinite(zero).all()
            & (scale > 0).all()
        )
        if not bool(valid):
            if not bool(torch.isfinite(scale).all()) or not bool(
                torch.isfinite(zero).all()
            ):
                raise ValueError(
                    "KronQ affine parameters contain non-finite values."
                )
            raise ValueError("KronQ scales must be strictly positive.")
    else:
        if not _all_finite_chunked(scale) or not _all_finite_chunked(zero):
            raise ValueError("KronQ affine parameters contain non-finite values.")
        if not bool((scale > 0).all()):
            raise ValueError("KronQ scales must be strictly positive.")
    if gid is None:
        if scale.ndim == 1:
            if scale.shape != (rows,) or zero.shape != (rows,):
                raise ValueError(
                    f"KronQ per-row parameters must have shape {(rows,)}, "
                    f"got scale {tuple(scale.shape)} and zero {tuple(zero.shape)}."
                )
            _validate_zero_points(zero, bits)
            return scale, zero, None, True
        groups = group_count(columns, group_size)
        if tuple(scale.shape) != (rows, groups) or tuple(zero.shape) != (rows, groups):
            raise ValueError(
                f"KronQ per-group parameters must have shape {(rows, groups)}, "
                f"got scale {tuple(scale.shape)} and zero {tuple(zero.shape)}."
            )
        _validate_zero_points(zero, bits)
        if groups == 1:
            # A single group needs no column index or expanded plane.
            return scale, zero, None, False
        effective = columns if group_size in (None, -1) else int(group_size)
        group_of_col = torch.arange(
            columns, device=device, dtype=torch.int64
        ) // effective
        return scale, zero, group_of_col, False
    if not isinstance(gid, torch.Tensor) or gid.dtype != torch.int32:
        raise ValueError("KronQ gid must be an int32 torch.Tensor.")
    if gid.ndim != 1 or gid.shape != (columns,):
        raise ValueError(
            f"KronQ gid must have shape {(columns,)}, got {tuple(gid.shape)}."
        )
    groups = group_count(columns, group_size)
    if tuple(scale.shape) != (rows, groups) or tuple(zero.shape) != (rows, groups):
        raise ValueError(
            f"KronQ per-group parameters must have shape {(rows, groups)}, "
            f"got scale {tuple(scale.shape)} and zero {tuple(zero.shape)}."
        )
    if bool(((gid < 0) | (gid >= groups)).any()):
        raise ValueError(
            f"KronQ gid entries must be in [0, {groups - 1}]."
        )
    index = gid.to(device=device, dtype=torch.int64)
    # Validate only the groups referenced by the group map, matching the
    # previous expanded-zero validation.
    used = torch.zeros((groups,), dtype=torch.bool, device=device)
    used[index] = True
    _validate_zero_points(zero, bits, used_groups=used)
    return scale, zero, index, False


def _expand_affine_columns(
    tensor: torch.Tensor,
    column_index,
    row_broadcast: bool,
) -> torch.Tensor:
    """Expand one compact grid to ``[rows, columns]`` only when it is grouped."""

    if row_broadcast:
        return tensor.unsqueeze(1)
    if column_index is None:
        return tensor
    return tensor.index_select(1, column_index)


def encode_affine(
    weight: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    bits: int,
    *,
    gid: torch.Tensor | None = None,
    group_size: int | None = None,
) -> torch.Tensor:
    """Round a weight matrix to codes using the stored affine grid."""

    bits = _validate_bits(bits)
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError("KronQ weight must be a two-dimensional tensor.")
    rows, columns = weight.shape
    if rows <= 0 or columns <= 0:
        raise ValueError("KronQ weight must be non-empty.")
    if not weight.is_floating_point():
        raise ValueError("KronQ weight must be a floating tensor.")
    if not _all_finite_chunked(weight):
        raise ValueError("KronQ weight contains non-finite values.")
    dtype = _work_dtype(weight)
    scale_work, zero_work, column_index, row_broadcast = _prepare_affine_params(
        scale.to(device=weight.device, dtype=dtype),
        zero.to(device=weight.device, dtype=dtype),
        rows, columns, bits, gid, group_size, weight.device,
    )
    max_code = (1 << bits) - 1
    work = weight.to(
        dtype=dtype, copy=True, memory_format=torch.contiguous_format
    )
    scale_exp = _expand_affine_columns(scale_work, column_index, row_broadcast)
    work.div_(scale_exp)
    del scale_exp
    work.round_()
    zero_exp = _expand_affine_columns(zero_work, column_index, row_broadcast)
    work.add_(zero_exp)
    del zero_exp
    work.clamp_(0, max_code)
    return work.to(torch.uint8)


def decode_affine(
    codes: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    bits: int,
    *,
    gid: torch.Tensor | None = None,
    group_size: int | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Decode integer codes on the stored affine grid."""

    bits = _validate_bits(bits)
    if not isinstance(codes, torch.Tensor) or codes.ndim != 2:
        raise ValueError("KronQ codes must be a two-dimensional tensor.")
    rows, columns = codes.shape
    if rows <= 0 or columns <= 0:
        raise ValueError("KronQ codes must be non-empty.")
    if codes.dtype.is_floating_point or codes.dtype == torch.bool:
        raise TypeError("KronQ codes must be an integer tensor.")
    limit = 1 << bits
    code_min, code_max = torch.aminmax(codes)
    if int(code_min) < 0 or int(code_max) >= limit:
        raise ValueError(f"KronQ code out of range for {bits}-bit grid.")
    out_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    if dtype is not None and dtype not in (torch.float32, torch.float64):
        raise ValueError("KronQ decode dtype must be float32 or float64.")
    if scale.dtype == torch.float64 or zero.dtype == torch.float64:
        out_dtype = torch.float64
    scale_work, zero_work, column_index, row_broadcast = _prepare_affine_params(
        scale.to(device=codes.device, dtype=out_dtype),
        zero.to(device=codes.device, dtype=out_dtype),
        rows, columns, bits, gid, group_size, codes.device,
    )
    decoded = codes.to(
        out_dtype, memory_format=torch.contiguous_format
    )
    zero_exp = _expand_affine_columns(zero_work, column_index, row_broadcast)
    decoded.sub_(zero_exp)
    del zero_exp
    scale_exp = _expand_affine_columns(
        scale_work, column_index, row_broadcast
    )
    decoded.mul_(scale_exp)
    del scale_exp
    return decoded


def decode_kronq_weight(
    packed: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
    bits: int,
    group_size: int | None,
    gid: torch.Tensor | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Decode packed working-domain codes in wide precision."""

    if dtype not in (torch.float32, torch.float64):
        raise ValueError("KronQ decode dtype must be float32 or float64.")
    codes = unpack_codes(packed, out_features, in_features, bits)
    scale_work = scale.to(dtype=dtype)
    zero_work = zero.to(dtype=dtype)
    return decode_affine(
        codes, scale_work, zero_work, bits, gid=gid, group_size=group_size,
        dtype=dtype,
    )


def recover_codes(
    weight: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    bits: int,
    *,
    gid: torch.Tensor | None = None,
    group_size: int | None = None,
) -> torch.Tensor:
    """Re-encode decoded weights with the stored affine grid."""

    return encode_affine(
        weight, scale, zero, bits, gid=gid, group_size=group_size
    )


def validate_kronq_tensors(
    packed: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    *,
    input_mul: torch.Tensor,
    output_mul: torch.Tensor,
    in_features: int,
    out_features: int,
    bits: int,
    group_size: int | None,
    rotation: str,
    gid: torch.Tensor | None = None,
) -> None:
    """Validate the persisted ``kronq-v1`` buffers of one projection."""

    bits = _validate_bits(bits)
    in_features = _validate_positive_int(in_features, "in_features")
    out_features = _validate_positive_int(out_features, "out_features")
    _validate_group_size(group_size)
    if rotation not in ("hadamard", "none"):
        raise ValueError(f"KronQ rotation must be 'hadamard' or 'none', got {rotation!r}.")
    if not isinstance(packed, torch.Tensor) or packed.ndim != 2:
        raise ValueError("KronQ packed codes must be a two-dimensional tensor.")
    if packed.dtype != torch.uint8:
        raise ValueError(f"KronQ packed codes must have dtype uint8, got {packed.dtype}.")
    if tuple(packed.shape) != (out_features, packed_bytes(in_features, bits)):
        raise ValueError(
            f"KronQ packed codes must have shape "
            f"{(out_features, packed_bytes(in_features, bits))}, got {tuple(packed.shape)}."
        )
    groups = group_count(in_features, group_size)
    grouped = _is_grouped(group_size)
    if not isinstance(scale, torch.Tensor) or scale.dtype != torch.float16:
        raise ValueError("KronQ scale must be a float16 torch.Tensor.")
    if not isinstance(zero, torch.Tensor) or zero.dtype != torch.float16:
        raise ValueError("KronQ zero must be a float16 torch.Tensor.")
    if tuple(scale.shape) != (out_features, groups) or tuple(zero.shape) != (out_features, groups):
        raise ValueError(
            f"KronQ scale and zero must have shape {(out_features, groups)}, "
            f"got {tuple(scale.shape)} and {tuple(zero.shape)}."
        )
    for name, tensor in (("scale", scale), ("zero", zero)):
        if tensor.device != packed.device:
            raise ValueError(f"KronQ {name} must be on the same device as packed codes.")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"KronQ {name} contains non-finite values.")
    if not bool((scale > 0).all()):
        raise ValueError("KronQ scales must be strictly positive.")
    max_code = (1 << bits) - 1
    if bool(((zero < 0) | (zero > max_code)).any()):
        raise ValueError(f"KronQ zero points must be in [0, {max_code}].")
    if not bool(torch.equal(zero, torch.round(zero))):
        raise ValueError("KronQ zero points must be integer-valued.")
    if grouped:
        if gid is None:
            raise ValueError("KronQ grouped layout requires a gid tensor.")
        if not isinstance(gid, torch.Tensor) or gid.dtype != torch.int32:
            raise ValueError("KronQ gid must be an int32 torch.Tensor.")
        if tuple(gid.shape) != (in_features,):
            raise ValueError(
                f"KronQ gid must have shape {(in_features,)}, got {tuple(gid.shape)}."
            )
        if gid.device != packed.device:
            raise ValueError("KronQ gid must be on the same device as packed codes.")
        if bool((gid < 0).any()) or bool((gid >= groups).any()):
            raise ValueError(f"KronQ gid entries must be in [0, {groups - 1}].")
    elif gid is not None:
        raise ValueError("KronQ ungrouped layout must not carry a gid tensor.")
    for name, tensor, width in (
        ("input_mul", input_mul, in_features),
        ("output_mul", output_mul, out_features),
    ):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.float16:
            raise ValueError(f"KronQ {name} must be a float16 torch.Tensor.")
        if tuple(tensor.shape) != (width,):
            raise ValueError(
                f"KronQ {name} must have shape {(width,)}, got {tuple(tensor.shape)}."
            )
        if tensor.device != packed.device:
            raise ValueError(f"KronQ {name} must be on the same device as packed codes.")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"KronQ {name} contains non-finite values.")
        if bool((tensor == 0).any()):
            raise ValueError(f"KronQ {name} must be non-zero.")


__all__ = [
    "LAYOUT_ID",
    "LAYOUT_VERSION",
    "KRONQ_LAYOUT_VERSION",
    "SUPPORTED_BITS",
    "KRONQ_BITS",
    "codes_per_byte",
    "packed_bytes",
    "group_count",
    "payload_bytes",
    "stored_bpw",
    "pack_codes",
    "unpack_codes",
    "encode_affine",
    "decode_affine",
    "decode_kronq_weight",
    "recover_codes",
    "validate_kronq_tensors",
]
