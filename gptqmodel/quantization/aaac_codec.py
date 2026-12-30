# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Clean-room codec for the AAAC dual-codebook weight format.

The format stores two shared 16-entry codebooks, four-bit indices for every
padded weight column, per-group positive scales and a per-selection-group
choice of table.  Bitmap and byte orders follow the local specification:
indices are nibble-packed low-first, selection bits are stored across the
whole matrix row-major with the low bit first, and multi-byte scale/table
values are little-endian.
"""

from __future__ import annotations

import math

import torch


AAAC_LAYOUT_VERSION = "aaac-v1"
AAAC_BITS = 4
AAAC_TABLE_SIZE = 16
AAAC_NUM_TABLES = 2
AAAC_GROUP_SIZES = (16, 128)


def _as_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return int(value)


def validate_group_size(group_size: int) -> int:
    group_size = _as_int(group_size, "group_size")
    if group_size not in AAAC_GROUP_SIZES:
        raise ValueError(f"AAAC group_size must be one of {AAAC_GROUP_SIZES}, got {group_size}")
    return group_size


def validate_selection_group_size(selection_group_size: int, group_size: int) -> int:
    group_size = validate_group_size(group_size)
    selection_group_size = _as_int(selection_group_size, "selection_group_size")
    if selection_group_size <= 0 or group_size % selection_group_size != 0:
        raise ValueError(
            "AAAC selection_group_size must be a positive divisor of group_size, "
            f"got selection_group_size={selection_group_size}, group_size={group_size}"
        )
    return selection_group_size


def scale_type_for_group_size(group_size: int) -> str:
    group_size = validate_group_size(group_size)
    return "e4m3fn" if group_size == 16 else "fp16"


def scale_bytes_for_group_size(group_size: int) -> int:
    group_size = validate_group_size(group_size)
    return 1 if group_size == 16 else 2


def padded_in_features(in_features: int, group_size: int) -> int:
    in_features = _as_int(in_features, "in_features")
    group_size = validate_group_size(group_size)
    if in_features <= 0:
        raise ValueError(f"in_features must be positive, got {in_features}")
    return math.ceil(in_features / group_size) * group_size


def scale_group_count(in_features: int, group_size: int) -> int:
    return padded_in_features(in_features, group_size) // validate_group_size(group_size)


def selection_group_count(in_features: int, group_size: int, selection_group_size: int) -> int:
    selection_group_size = validate_selection_group_size(selection_group_size, group_size)
    return padded_in_features(in_features, group_size) // selection_group_size


def selection_bitmap_bytes(out_features: int, selection_groups: int) -> int:
    out_features = _as_int(out_features, "out_features")
    selection_groups = _as_int(selection_groups, "selection_groups")
    if out_features <= 0 or selection_groups <= 0:
        raise ValueError("selection bitmap dimensions must be positive")
    return math.ceil(out_features * selection_groups / 8)


def payload_bytes(
    out_features: int,
    in_features: int,
    group_size: int,
    selection_group_size: int,
) -> int:
    out_features = _as_int(out_features, "out_features")
    if out_features <= 0:
        raise ValueError(f"out_features must be positive, got {out_features}")
    group_size = validate_group_size(group_size)
    selection_group_size = validate_selection_group_size(selection_group_size, group_size)
    padded = padded_in_features(in_features, group_size)
    total = out_features * padded
    scale_groups = total // group_size
    size = total // 2 + scale_bytes_for_group_size(group_size) * scale_groups + 64
    if selection_group_size < group_size:
        size += math.ceil(total / (8 * selection_group_size))
    return size


def estimate_bpw(
    out_features: int,
    in_features: int,
    group_size: int,
    selection_group_size: int,
) -> float:
    out_features = _as_int(out_features, "out_features")
    in_features = _as_int(in_features, "in_features")
    if out_features <= 0 or in_features <= 0:
        raise ValueError("matrix dimensions must be positive")
    return (
        8.0 * payload_bytes(out_features, in_features, group_size, selection_group_size) / (out_features * in_features)
    )


def pack_indices(codes: torch.Tensor) -> torch.Tensor:
    if codes.ndim != 2:
        raise ValueError(f"codes must be 2-D, got shape {tuple(codes.shape)}")
    if codes.dtype.is_floating_point or codes.dtype.is_complex or codes.dtype == torch.bool:
        raise ValueError(f"codes must have an integer dtype, got {codes.dtype}")
    width = codes.shape[1]
    if width == 0 or width % 2:
        raise ValueError(f"padded width must be even and positive, got {width}")
    if torch.any(codes < 0) or torch.any(codes > 15):
        raise ValueError("codes must be in [0, 15]")
    low = codes[:, 0::2].to(torch.int64) & 0x0F
    high = codes[:, 1::2].to(torch.int64) & 0x0F
    return ((low | (high << 4)).to(torch.uint8)).contiguous()


def unpack_indices(packed: torch.Tensor, out_features: int, padded_in_features: int) -> torch.Tensor:
    out_features = _as_int(out_features, "out_features")
    padded_in_features = _as_int(padded_in_features, "padded_in_features")
    if padded_in_features <= 0 or padded_in_features % 2:
        raise ValueError("padded_in_features must be positive and even")
    if packed.dtype != torch.uint8:
        raise ValueError(f"packed indices must be uint8, got {packed.dtype}")
    expected = (out_features, padded_in_features // 2)
    if tuple(packed.shape) != expected:
        raise ValueError(f"packed indices shape must be {expected}, got {tuple(packed.shape)}")
    codes = torch.empty((out_features, padded_in_features), dtype=torch.int64, device=packed.device)
    codes[:, 0::2] = (packed & 0x0F).to(torch.int64)
    codes[:, 1::2] = ((packed >> 4) & 0x0F).to(torch.int64)
    return codes


def _decode_scale_magnitudes(scale_bytes: torch.Tensor, group_size: int) -> torch.Tensor:
    if group_size == 128:
        lo = scale_bytes[..., 0].to(torch.int32)
        hi = scale_bytes[..., 1].to(torch.int32)
        bits = lo | (hi << 8)
        magnitude_bits = bits & 0x7FFF
        # A positive half-precision value has its sign bit clear, so the
        # magnitude fits in a signed int16 bit pattern without overflow.
        return magnitude_bits.to(torch.int16).view(torch.float16).to(torch.float32)
    if group_size == 16:
        magnitude = (scale_bytes[..., 0].to(torch.int32) & 0x7F).to(torch.uint8)
        return magnitude.view(torch.float8_e4m3fn).to(torch.float32)
    raise ValueError(f"unsupported AAAC scale group size: {group_size}")


def _scale_sign_bits(scale_bytes: torch.Tensor, group_size: int) -> torch.Tensor:
    if group_size == 128:
        return (scale_bytes[..., 1] & 0x80) != 0
    if group_size == 16:
        return (scale_bytes[..., 0] & 0x80) != 0
    raise ValueError(f"unsupported AAAC scale group size: {group_size}")


# Bound per-chunk scale working memory in elements (FP64 values are 8 bytes).
_SCALE_CHUNK_ELEMENTS = 2_000_000


def encode_scales(
    weight: torch.Tensor,
    group_size: int,
    selection_group_size: int,
    selection: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2-D, got shape {tuple(weight.shape)}")
    group_size = validate_group_size(group_size)
    selection_group_size = validate_selection_group_size(selection_group_size, group_size)
    out_features, in_features = weight.shape
    if out_features <= 0 or in_features <= 0:
        raise ValueError("weight dimensions must be positive")
    if not torch.isfinite(weight).all():
        raise ValueError("weight must contain only finite values")

    padded = padded_in_features(in_features, group_size)
    groups = padded // group_size
    if selection_group_size == group_size and selection is not None:
        if not isinstance(selection, torch.Tensor):
            raise ValueError("selection must be a tensor")
        if selection.ndim != 2 or tuple(selection.shape) != (out_features, groups):
            raise ValueError(f"selection must have shape ({out_features}, {groups}), got {tuple(selection.shape)}")

    scale_d = 2 if group_size == 128 else 1
    raw_bytes = torch.empty((out_features, groups, scale_d), dtype=torch.uint8, device=weight.device)
    magnitude_out = torch.empty((out_features, groups), dtype=torch.float32, device=weight.device)
    chunk_rows = max(1, min(out_features, _SCALE_CHUNK_ELEMENTS // max(1, padded)))
    for start in range(0, out_features, chunk_rows):
        stop = min(start + chunk_rows, out_features)
        rows = stop - start
        # One bounded FP64 row tile, padded to the group width.  Padding stays
        # zero so the padded tail never contributes to absmax.
        work = torch.zeros((rows, padded), dtype=torch.float64, device=weight.device)
        work[:, :in_features].copy_(weight[start:stop])
        grouped = work.reshape(rows, groups, group_size)
        absmax = grouped.abs().amax(dim=2)
        divisor = 7.0 if group_size == 128 else 6.0
        raw = absmax / divisor
        zero_group = absmax == 0

        max_finite = 65504.0 if group_size == 128 else 448.0
        if torch.any(~torch.isfinite(raw)):
            raise ValueError("AAAC scale computation produced a non-finite value")
        if torch.any(raw > max_finite):
            raise ValueError(f"AAAC scale exceeds the representable range for group_size={group_size}")

        if group_size == 128:
            converted = raw.to(torch.float16)
            magnitude = converted.to(torch.float32)
        else:
            converted = raw.to(torch.float8_e4m3fn)
            magnitude = converted.to(torch.float32)

        if torch.any(~torch.isfinite(magnitude)):
            raise ValueError("AAAC scale is not finite after storage rounding")
        rounded_to_zero = (~zero_group) & (magnitude == 0)
        if torch.any(rounded_to_zero):
            raise ValueError("AAAC nonzero scale rounds to zero")

        magnitude = torch.where(zero_group, torch.ones_like(magnitude), magnitude)
        # Rebuild the storage encoding from the decoded magnitude so that a zero
        # group becomes exactly 1.0 and sign handling stays explicit.
        if group_size == 128:
            bits = magnitude.to(torch.float16).view(torch.uint16).to(torch.int32)
            bits = torch.where(zero_group, torch.full_like(bits, 0x3C00), bits)
            lo = (bits & 0xFF).to(torch.uint8)
            hi = ((bits >> 8) & 0xFF).to(torch.uint8)
            raw_chunk = torch.stack((lo, hi), dim=-1)
        else:
            magnitude_u8 = magnitude.to(torch.float8_e4m3fn).view(torch.uint8)
            magnitude_u8 = torch.where(zero_group, torch.full_like(magnitude_u8, 0x38), magnitude_u8)
            raw_chunk = magnitude_u8.unsqueeze(-1)

        if selection_group_size == group_size:
            if selection is not None:
                sign = selection[start:stop].to(torch.int64) != 0
                if group_size == 128:
                    hi = raw_chunk[..., 1]
                    raw_chunk[..., 1] = torch.where(sign, hi | 0x80, hi & 0x7F)
                else:
                    raw = raw_chunk[..., 0]
                    raw_chunk[..., 0] = torch.where(sign, raw | 0x80, raw & 0x7F)
        else:
            # The sign bit is reserved and must remain clear when selection is
            # stored in the separate bitmap.
            if group_size == 128:
                raw_chunk[..., 1] = raw_chunk[..., 1] & 0x7F
            else:
                raw_chunk[..., 0] = raw_chunk[..., 0] & 0x7F

        raw_bytes[start:stop] = raw_chunk
        magnitude_out[start:stop] = magnitude
        del work, grouped, absmax, raw, magnitude, raw_chunk

    return raw_bytes.contiguous(), magnitude_out.contiguous()


def decode_scales(
    scale_bytes: torch.Tensor, group_size: int, selection_group_size: int
) -> tuple[torch.Tensor, torch.Tensor | None]:
    group_size = validate_group_size(group_size)
    selection_group_size = validate_selection_group_size(selection_group_size, group_size)
    expected_d = scale_bytes_for_group_size(group_size)
    if scale_bytes.ndim != 3 or scale_bytes.shape[2] != expected_d:
        raise ValueError(f"scale_bytes must have shape [N, groups, {expected_d}], got {tuple(scale_bytes.shape)}")
    if scale_bytes.dtype != torch.uint8:
        raise ValueError(f"scale_bytes must be uint8, got {scale_bytes.dtype}")
    magnitudes = _decode_scale_magnitudes(scale_bytes, group_size)
    signs = _scale_sign_bits(scale_bytes, group_size)
    if selection_group_size == group_size:
        return magnitudes, signs
    if torch.any(signs):
        raise ValueError("AAAC sign bits must be zero when selection uses a bitmap")
    return magnitudes, None


def encode_tables(tables: torch.Tensor) -> torch.Tensor:
    if not isinstance(tables, torch.Tensor):
        raise ValueError("tables must be a tensor")
    if tuple(tables.shape) != (AAAC_NUM_TABLES, AAAC_TABLE_SIZE):
        raise ValueError(f"tables must have shape ({AAAC_NUM_TABLES}, {AAAC_TABLE_SIZE}), got {tuple(tables.shape)}")
    # PyTorch's float -> bfloat16 cast uses round-to-nearest-even.
    encoded = tables.to(torch.bfloat16).contiguous()
    if not torch.isfinite(encoded).all():
        raise ValueError("AAAC tables must be finite after BF16 rounding")
    return encoded


def decode_tables(tables: torch.Tensor) -> torch.Tensor:
    if not isinstance(tables, torch.Tensor):
        raise ValueError("tables must be a tensor")
    if tuple(tables.shape) != (AAAC_NUM_TABLES, AAAC_TABLE_SIZE):
        raise ValueError(f"tables must have shape ({AAAC_NUM_TABLES}, {AAAC_TABLE_SIZE}), got {tuple(tables.shape)}")
    if not torch.isfinite(tables).all():
        raise ValueError("AAAC tables must contain only finite values")
    return tables.to(torch.float32)


def pack_selection(selection: torch.Tensor) -> torch.Tensor:
    if not isinstance(selection, torch.Tensor):
        raise ValueError("selection must be a tensor")
    if selection.ndim != 2:
        raise ValueError(f"selection must be 2-D, got shape {tuple(selection.shape)}")
    out_features, groups = selection.shape
    if out_features <= 0 or groups <= 0:
        raise ValueError("selection dimensions must be positive")
    if selection.dtype == torch.bool:
        bits = selection.to(torch.int64)
    elif selection.dtype.is_floating_point:
        raise ValueError("selection must be boolean or integer")
    else:
        bits = (selection.to(torch.int64) != 0).to(torch.int64)
    flat = bits.reshape(-1)
    total = flat.numel()
    padded = ((total + 7) // 8) * 8
    if padded != total:
        flat = torch.cat((flat, torch.zeros(padded - total, dtype=torch.int64, device=flat.device)))
    weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.int64, device=flat.device)
    packed = (flat.reshape(-1, 8) * weights).sum(dim=1).to(torch.uint8)
    return packed.contiguous()


def unpack_selection(
    bitmap: torch.Tensor,
    out_features: int,
    selection_groups: int,
    *,
    row_start: int = 0,
    row_end: int | None = None,
) -> torch.Tensor:
    out_features = _as_int(out_features, "out_features")
    selection_groups = _as_int(selection_groups, "selection_groups")
    if out_features <= 0 or selection_groups <= 0:
        raise ValueError("selection dimensions must be positive")
    if bitmap.dtype != torch.uint8:
        raise ValueError(f"selection bitmap must be uint8, got {bitmap.dtype}")
    expected_bytes = selection_bitmap_bytes(out_features, selection_groups)
    if bitmap.ndim != 1 or bitmap.shape[0] != expected_bytes:
        raise ValueError(f"selection bitmap shape must be ({expected_bytes},), got {tuple(bitmap.shape)}")
    if row_end is None:
        row_end = out_features
    if not 0 <= row_start <= row_end <= out_features:
        raise ValueError(f"invalid selection row tile [{row_start}, {row_end})")
    total = out_features * selection_groups
    remainder = total % 8
    if remainder and torch.any(bitmap[-1] >> remainder != 0):
        raise ValueError("AAAC selection bitmap has nonzero padding bits")
    first_bit = row_start * selection_groups
    last_bit = row_end * selection_groups
    first_byte, offset = divmod(first_bit, 8)
    tile_bytes = bitmap[first_byte : (last_bit + 7) // 8]
    shifts = torch.arange(8, dtype=torch.uint8, device=bitmap.device)
    bits = ((tile_bytes.unsqueeze(1) >> shifts) & 1).reshape(-1)
    bits = bits[offset : offset + last_bit - first_bit]
    return bits.to(torch.bool).reshape(row_end - row_start, selection_groups)


def decode_weight_tile(
    indices: torch.Tensor,
    scales: torch.Tensor,
    tables: torch.Tensor,
    selection: torch.Tensor | None,
    out_features: int,
    in_features: int,
    group_size: int,
    selection_group_size: int,
    row_start: int = 0,
    row_end: int | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Decode a bounded row tile of an AAAC payload.

    Only the requested rows are unpacked and expanded, so callers can keep
    peak temporary storage bounded by the tile size rather than the full
    matrix.  The returned tensor is trimmed to the logical input width.
    """

    out_features = _as_int(out_features, "out_features")
    in_features = _as_int(in_features, "in_features")
    group_size = validate_group_size(group_size)
    selection_group_size = validate_selection_group_size(selection_group_size, group_size)
    if row_end is None:
        row_end = out_features
    if not (0 <= row_start <= row_end <= out_features):
        raise ValueError(f"invalid row tile [{row_start}, {row_end}) for out_features={out_features}")
    padded = padded_in_features(in_features, group_size)
    scale_groups = padded // group_size
    selection_groups = padded // selection_group_size
    expected_indices = (out_features, padded // 2)
    if indices.dtype != torch.uint8 or tuple(indices.shape) != expected_indices:
        raise ValueError(
            f"indices must be uint8 with shape {expected_indices}, got {indices.dtype} {tuple(indices.shape)}"
        )
    scale_d = scale_bytes_for_group_size(group_size)
    expected_scales = (out_features, scale_groups, scale_d)
    if scales.dtype != torch.uint8 or tuple(scales.shape) != expected_scales:
        raise ValueError(
            f"scales must be uint8 with shape {expected_scales}, got {scales.dtype} {tuple(scales.shape)}"
        )
    if tables.dtype != torch.bfloat16 or tuple(tables.shape) != (
        AAAC_NUM_TABLES,
        AAAC_TABLE_SIZE,
    ):
        raise ValueError(f"tables must be bfloat16 with shape ({AAAC_NUM_TABLES}, {AAAC_TABLE_SIZE})")
    if row_start == row_end:
        return torch.empty((0, in_features), dtype=dtype, device=indices.device)

    row_indices = indices[row_start:row_end]
    row_scales = scales[row_start:row_end]
    magnitudes, sign_selection = decode_scales(row_scales, group_size, selection_group_size)
    if selection_group_size == group_size:
        if sign_selection is None:
            raise ValueError("missing sign selection")
        sigma = sign_selection
    else:
        if selection is None:
            raise ValueError("selection bitmap is required")
        sigma = unpack_selection(selection, out_features, selection_groups, row_start=row_start, row_end=row_end)

    # Keep the unpacked codes and the per-element table selector in compact
    # INT32 planes.  The previous path expanded both to INT64, materialized an
    # expanded scale plane and kept the gather and product planes beside them.
    rows = row_end - row_start
    codes = torch.empty((rows, padded), dtype=torch.int32, device=indices.device)
    packed_i32 = row_indices.to(torch.int32)
    codes[:, 0::2] = packed_i32 & 0x0F
    codes[:, 1::2] = packed_i32 >> 4
    del packed_i32
    sigma_i32 = sigma.to(torch.int32).repeat_interleave(selection_group_size, dim=1)
    sigma_i32.mul_(AAAC_TABLE_SIZE)
    codes.add_(sigma_i32)
    del sigma_i32
    table_values = decode_tables(tables).reshape(-1)
    gathered = table_values[codes]
    del codes
    gathered = gathered.reshape(rows, padded // group_size, group_size)
    gathered.mul_(magnitudes.unsqueeze(-1))
    decoded = gathered.reshape(rows, padded)[:, :in_features]
    return decoded.to(dtype).contiguous()


def decode_weight(
    indices: torch.Tensor,
    scales: torch.Tensor,
    tables: torch.Tensor,
    selection: torch.Tensor | None,
    out_features: int,
    in_features: int,
    group_size: int,
    selection_group_size: int,
) -> torch.Tensor:
    return decode_weight_tile(
        indices,
        scales,
        tables,
        selection,
        out_features,
        in_features,
        group_size,
        selection_group_size,
        row_start=0,
        row_end=out_features,
        dtype=torch.float32,
    )


def validate_aaac_tensors(
    indices: torch.Tensor,
    scales: torch.Tensor,
    tables: torch.Tensor,
    selection: torch.Tensor | None,
    *,
    out_features: int,
    in_features: int,
    group_size: int,
    selection_group_size: int,
) -> None:
    out_features = _as_int(out_features, "out_features")
    in_features = _as_int(in_features, "in_features")
    group_size = validate_group_size(group_size)
    selection_group_size = validate_selection_group_size(selection_group_size, group_size)
    if out_features <= 0 or in_features <= 0:
        raise ValueError("matrix dimensions must be positive")

    padded = padded_in_features(in_features, group_size)
    scale_groups = padded // group_size
    selection_groups = padded // selection_group_size
    scale_d = scale_bytes_for_group_size(group_size)

    if not isinstance(indices, torch.Tensor) or not isinstance(scales, torch.Tensor):
        raise ValueError("indices and scales must be tensors")
    if indices.dtype != torch.uint8:
        raise ValueError(f"indices must be uint8, got {indices.dtype}")
    if tuple(indices.shape) != (out_features, padded // 2):
        raise ValueError(f"indices shape must be {(out_features, padded // 2)}, got {tuple(indices.shape)}")
    if scales.dtype != torch.uint8:
        raise ValueError(f"scales must be uint8, got {scales.dtype}")
    if tuple(scales.shape) != (out_features, scale_groups, scale_d):
        raise ValueError(f"scales shape must be {(out_features, scale_groups, scale_d)}, got {tuple(scales.shape)}")
    if not isinstance(tables, torch.Tensor):
        raise ValueError("tables must be a tensor")
    if tables.dtype != torch.bfloat16:
        raise ValueError(f"tables must be bfloat16, got {tables.dtype}")
    if tuple(tables.shape) != (AAAC_NUM_TABLES, AAAC_TABLE_SIZE):
        raise ValueError(f"tables shape must be {(AAAC_NUM_TABLES, AAAC_TABLE_SIZE)}, got {tuple(tables.shape)}")
    if not torch.isfinite(tables).all():
        raise ValueError("AAAC tables contain non-finite values")

    devices = {indices.device, scales.device, tables.device}
    if selection is not None:
        if not isinstance(selection, torch.Tensor):
            raise ValueError("selection must be a tensor")
        devices.add(selection.device)
    if len(devices) != 1:
        raise ValueError("AAAC payload tensors must be on the same device")

    magnitudes = _decode_scale_magnitudes(scales, group_size)
    if not torch.isfinite(magnitudes).all():
        raise ValueError("AAAC scales contain non-finite values")
    if torch.any(magnitudes <= 0):
        raise ValueError("AAAC scales must be positive and nonzero")
    signs = _scale_sign_bits(scales, group_size)
    if selection_group_size < group_size:
        if torch.any(signs):
            raise ValueError("AAAC sign bits must be zero when selection uses a bitmap")

    if selection_group_size == group_size:
        if selection is not None:
            raise ValueError("selection bitmap must be absent when S == group_size")
    else:
        if selection is None:
            raise ValueError("selection bitmap is required when S < group_size")
        if selection.dtype != torch.uint8:
            raise ValueError(f"selection bitmap must be uint8, got {selection.dtype}")
        expected_bytes = selection_bitmap_bytes(out_features, selection_groups)
        if selection.ndim != 1 or selection.shape[0] != expected_bytes:
            raise ValueError(f"selection bitmap shape must be ({expected_bytes},), got {tuple(selection.shape)}")
        total_bits = out_features * selection_groups
        remainder = total_bits % 8
        if remainder and torch.any(selection[-1] >> remainder != 0):
            raise ValueError("AAAC selection bitmap has nonzero padding bits")

    # Tail columns must have zero nibbles.  Since the padded width is always
    # even, all tail columns are whole bytes or the high nibble of one byte.
    tail_start_byte = in_features // 2
    if in_features % 2:
        # The high nibble of this byte is the first padded column.
        if torch.any((indices[:, tail_start_byte] >> 4) != 0):
            raise ValueError("AAAC indices have nonzero tail nibbles")
        if tail_start_byte + 1 < indices.shape[1]:
            if torch.any(indices[:, tail_start_byte + 1 :] != 0):
                raise ValueError("AAAC indices have nonzero tail nibbles")
    else:
        if tail_start_byte < indices.shape[1]:
            if torch.any(indices[:, tail_start_byte:] != 0):
                raise ValueError("AAAC indices have nonzero tail nibbles")

    # An extreme, unused table entry does not invalidate the stored weights.
    # Decode bounded tiles only if the maximum possible product can overflow.
    if magnitudes.amax().double() * tables.float().abs().amax().double() > torch.finfo(torch.float32).max:
        rows_per_tile = max(1, (1 << 20) // padded)
        for start in range(0, out_features, rows_per_tile):
            decoded = decode_weight_tile(
                indices,
                scales,
                tables,
                selection,
                out_features,
                in_features,
                group_size,
                selection_group_size,
                row_start=start,
                row_end=min(start + rows_per_tile, out_features),
            )
            if not torch.isfinite(decoded).all():
                raise ValueError("AAAC decoded weights must be finite in float32")
