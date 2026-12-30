# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed codec for DuQuant (layout ``duquant-v1``).

The codec implements the asymmetric per-row/per-token affine grid defined by
the DuQuant paper: scaled endpoints, FP16-rounded step size, explicit
round-to-nearest-even zero point and codes, and low-nibble-first packing.
"""

from __future__ import annotations

import math
from typing import Optional

import torch


LAYOUT_ID = "duquant-v1"
LAYOUT_VERSION = LAYOUT_ID
DUQUANT_LAYOUT_VERSION = LAYOUT_VERSION

SUPPORTED_BITS = (4,)
SUPPORTED_ACTIVATION_BITS = (4,)

MIN_SCALE = 1e-5
MAX_SCALE = 1e4
MAX_ZERO_POINT = 1e4

DEFAULT_CLIP_RATIO_WEIGHT = 0.8
DEFAULT_CLIP_RATIO_ACTIVATION = 0.9

_INTEGER_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)

__all__ = [
    "LAYOUT_ID",
    "LAYOUT_VERSION",
    "DUQUANT_LAYOUT_VERSION",
    "SUPPORTED_BITS",
    "SUPPORTED_ACTIVATION_BITS",
    "MIN_SCALE",
    "MAX_SCALE",
    "MAX_ZERO_POINT",
    "DEFAULT_CLIP_RATIO_WEIGHT",
    "DEFAULT_CLIP_RATIO_ACTIVATION",
    "validate_bits",
    "validate_activation_bits",
    "validate_block_size",
    "validate_clip_ratio",
    "round_nearest_even",
    "packed_bytes",
    "rotation_shape",
    "payload_bytes",
    "stored_bpw",
    "pack_codes",
    "unpack_codes",
    "quantize_affine",
    "dequantize_affine",
    "quantize_activation",
    "dequantize_activation",
    "encode_weight",
    "decode_weight",
    "validate_tensors",
]


def _validate_positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"DuQuant {name} must be a positive integer, got {value!r}.")
    return int(value)


def validate_bits(bits) -> int:
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in SUPPORTED_BITS:
        raise ValueError(f"DuQuant bits must be one of {SUPPORTED_BITS}, got {bits!r}.")
    return int(bits)


def validate_activation_bits(bits) -> int:
    if isinstance(bits, bool) or not isinstance(bits, int) or bits not in SUPPORTED_ACTIVATION_BITS:
        raise ValueError(f"DuQuant activation_bits must be one of {SUPPORTED_ACTIVATION_BITS}, got {bits!r}.")
    return int(bits)


def validate_block_size(block_size, in_features: Optional[int] = None) -> int:
    block_size = _validate_positive_int(block_size, "block_size")
    if in_features is not None:
        in_features = _validate_positive_int(in_features, "in_features")
        if in_features % block_size:
            raise ValueError(f"DuQuant block_size {block_size} must divide in_features {in_features}.")
    return block_size


def validate_clip_ratio(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"DuQuant {name} must be a finite number in (0, 1], got {value!r}.")
    value = float(value)
    if not math.isfinite(value) or not 0.0 < value <= 1.0:
        raise ValueError(f"DuQuant {name} must be in (0, 1], got {value!r}.")
    return value


def round_nearest_even(values: torch.Tensor) -> torch.Tensor:
    """Round float32 values to integers with ties-to-even semantics."""

    return torch.round(values.to(torch.float32))


def packed_bytes(in_features: int) -> int:
    in_features = _validate_positive_int(in_features, "in_features")
    return (in_features + 1) // 2


def rotation_shape(
    in_features: int,
    block_size: int,
    *,
    rotation: bool = True,
    permutation: bool = True,
    shared_rotation: bool = False,
) -> tuple[int, int, int, int]:
    """Shape of ``dq_rotations`` for the requested transform path."""

    in_features = _validate_positive_int(in_features, "in_features")
    block_size = validate_block_size(block_size)
    if not isinstance(rotation, bool) or not isinstance(permutation, bool) or not isinstance(shared_rotation, bool):
        raise ValueError("DuQuant rotation flags must be bool values.")
    if permutation and not rotation:
        raise ValueError("DuQuant permutation requires rotation to be enabled.")
    if not rotation:
        return (0, 1, block_size, block_size)
    validate_block_size(block_size, in_features)
    blocks = 1 if shared_rotation else in_features // block_size
    groups = 2 if permutation else 1
    return (groups, blocks, block_size, block_size)


def payload_bytes(
    out_features: int,
    in_features: int,
    block_size: int,
    *,
    rotation: bool = True,
    permutation: bool = True,
    shared_rotation: bool = False,
    include_bias: bool = False,
) -> int:
    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    block_size = validate_block_size(block_size)
    for flag, name in (
        (rotation, "rotation"),
        (permutation, "permutation"),
        (shared_rotation, "shared_rotation"),
        (include_bias, "include_bias"),
    ):
        if not isinstance(flag, bool):
            raise ValueError(f"DuQuant {name} must be a bool, got {flag!r}.")
    shape = rotation_shape(
        in_features,
        block_size,
        rotation=rotation,
        permutation=permutation,
        shared_rotation=shared_rotation,
    )
    rotation_bytes = 2 * math.prod(shape)
    total = out_features * packed_bytes(in_features) + 4 * out_features + 6 * in_features
    total += rotation_bytes
    if include_bias:
        total += 4 * out_features
    return total


def stored_bpw(
    out_features: int,
    in_features: int,
    block_size: int,
    *,
    rotation: bool = True,
    permutation: bool = True,
    shared_rotation: bool = False,
    include_bias: bool = False,
) -> float:
    out_features = _validate_positive_int(out_features, "out_features")
    in_features = _validate_positive_int(in_features, "in_features")
    total = payload_bytes(
        out_features,
        in_features,
        block_size,
        rotation=rotation,
        permutation=permutation,
        shared_rotation=shared_rotation,
        include_bias=include_bias,
    )
    return 8.0 * total / (out_features * in_features)


def _validate_code_matrix(codes: torch.Tensor, name: str) -> torch.Tensor:
    if not isinstance(codes, torch.Tensor):
        raise ValueError(f"DuQuant {name} must be a torch.Tensor.")
    if codes.ndim != 2:
        raise ValueError(f"DuQuant {name} must be two-dimensional, got {tuple(codes.shape)}.")
    if codes.shape[0] <= 0 or codes.shape[1] <= 0:
        raise ValueError(f"DuQuant {name} must have positive dimensions.")
    if codes.dtype not in _INTEGER_DTYPES:
        raise ValueError(f"DuQuant {name} must have an integer dtype, got {codes.dtype}.")
    if bool(codes.min()) < 0 or bool(codes.max()) > 15:
        raise ValueError(f"DuQuant {name} values must lie in [0, 15].")
    return codes


def pack_codes(codes: torch.Tensor) -> torch.Tensor:
    codes = _validate_code_matrix(codes, "codes")
    rows, columns = codes.shape
    padded_columns = (columns + 1) // 2 * 2
    padded = torch.zeros((rows, padded_columns), dtype=torch.uint8, device=codes.device)
    padded[:, :columns] = codes.to(torch.uint8)
    packed = torch.bitwise_or(padded[:, 0::2], torch.bitwise_left_shift(padded[:, 1::2], 4))
    return packed.to(torch.uint8)


def unpack_codes(packed: torch.Tensor, in_features: int) -> torch.Tensor:
    if not isinstance(packed, torch.Tensor):
        raise ValueError("DuQuant packed codes must be a torch.Tensor.")
    if packed.dtype != torch.uint8:
        raise ValueError(f"DuQuant packed codes must be uint8, got {packed.dtype}.")
    if packed.ndim != 2 or packed.shape[0] <= 0:
        raise ValueError(f"DuQuant packed codes must be nonempty 2-D, got {tuple(packed.shape)}.")
    in_features = _validate_positive_int(in_features, "in_features")
    expected = packed_bytes(in_features)
    if packed.shape[1] != expected:
        raise ValueError(
            f"DuQuant packed width {packed.shape[1]} does not match in_features {in_features} (expected {expected})."
        )
    if in_features % 2:
        tail = packed[:, -1]
        if bool(torch.any((tail >> 4) != 0)):
            raise ValueError("DuQuant packed codes have nonzero padding in the tail high nibble.")
    low = torch.bitwise_and(packed, 0x0F)
    high = torch.bitwise_and(torch.bitwise_right_shift(packed, 4), 0x0F)
    unpacked = torch.empty((packed.shape[0], packed.shape[1] * 2), dtype=torch.uint8, device=packed.device)
    unpacked[:, 0::2] = low
    unpacked[:, 1::2] = high
    return unpacked[:, :in_features]


def _validate_affine_inputs(x: torch.Tensor, clip_ratio: float) -> torch.Tensor:
    if not isinstance(x, torch.Tensor):
        raise ValueError("DuQuant input must be a torch.Tensor.")
    if x.ndim != 2:
        raise ValueError(f"DuQuant input must be two-dimensional, got {tuple(x.shape)}.")
    if x.shape[0] <= 0 or x.shape[1] <= 0:
        raise ValueError("DuQuant input must have positive dimensions.")
    work = x.to(torch.float32)
    if not bool(torch.isfinite(work).all()):
        raise ValueError("DuQuant input must be finite in float32.")
    validate_clip_ratio(clip_ratio, "clip_ratio")
    return work


def quantize_affine(x: torch.Tensor, clip_ratio: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize each row onto the asymmetric four-bit affine grid."""

    work = _validate_affine_inputs(x, clip_ratio)
    low = clip_ratio * torch.amin(work, dim=-1)
    high = clip_ratio * torch.amax(work, dim=-1)
    delta = torch.clamp((high - low) / 15.0, min=MIN_SCALE, max=MAX_SCALE)
    delta_fp16 = delta.to(torch.float16)
    # A narrow one-sided span can require a zero outside the stored range.
    # Include zero only for those rows, then encode against FP16 readback.
    refit = (low.abs() > MAX_ZERO_POINT * delta_fp16.float()) & ((low > 0) | (high < 0))
    refit_delta = torch.clamp(
        torch.maximum(high, -low) / 15.0,
        min=MIN_SCALE,
        max=MAX_SCALE,
    )
    low = torch.where(refit, low.clamp_max(0), low)
    delta_fp16 = torch.where(refit, refit_delta.to(torch.float16), delta_fp16)
    if not bool(torch.isfinite(delta_fp16).all()) or not bool((delta_fp16 > 0).all()):
        raise ValueError("DuQuant step size is not a finite positive float16 value.")
    delta_f32 = delta_fp16.to(torch.float32)
    zero_f = round_nearest_even(torch.clamp(-low / delta_f32, min=-MAX_ZERO_POINT, max=MAX_ZERO_POINT))
    zero_i16 = zero_f.to(torch.int16)
    codes_f = torch.clamp(
        round_nearest_even(work / delta_f32[:, None]) + zero_f[:, None],
        min=0.0,
        max=15.0,
    )
    if not bool(torch.isfinite(codes_f).all()):
        raise ValueError("DuQuant quantized codes are not finite.")
    codes = codes_f.to(torch.uint8)
    return codes, delta_fp16, zero_i16


def dequantize_affine(codes: torch.Tensor, delta: torch.Tensor, zero: torch.Tensor) -> torch.Tensor:
    if (
        not isinstance(codes, torch.Tensor)
        or not isinstance(delta, torch.Tensor)
        or not isinstance(zero, torch.Tensor)
    ):
        raise ValueError("DuQuant dequantize inputs must be tensors.")
    if codes.ndim != 2 or codes.dtype not in _INTEGER_DTYPES:
        raise ValueError("DuQuant codes must be a 2-D integer tensor.")
    rows = codes.shape[0]
    if delta.shape != (rows,) or delta.dtype != torch.float16:
        raise ValueError(f"DuQuant delta must be float16 of shape ({rows},).")
    if zero.shape != (rows,) or zero.dtype != torch.int16:
        raise ValueError(f"DuQuant zero must be int16 of shape ({rows},).")
    if not bool(torch.isfinite(delta).all()) or not bool((delta > 0).all()):
        raise ValueError("DuQuant delta must be finite and positive.")
    delta_f = delta.to(torch.float32)
    zero_f = zero.to(torch.float32)
    return (codes.to(torch.float32) - zero_f[:, None]) * delta_f[:, None]


def quantize_activation(
    x: torch.Tensor, clip_ratio: float = DEFAULT_CLIP_RATIO_ACTIVATION
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return quantize_affine(x, clip_ratio)


def dequantize_activation(codes: torch.Tensor, delta: torch.Tensor, zero: torch.Tensor) -> torch.Tensor:
    return dequantize_affine(codes, delta, zero)


def encode_weight(
    weight: torch.Tensor, clip_ratio: float = DEFAULT_CLIP_RATIO_WEIGHT
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
        raise ValueError("DuQuant weight must be a two-dimensional tensor.")
    codes, delta, zero = quantize_affine(weight, clip_ratio)
    return pack_codes(codes), delta, zero


def decode_weight(
    packed: torch.Tensor,
    delta: torch.Tensor,
    zero: torch.Tensor,
    *,
    in_features: int,
) -> torch.Tensor:
    if not isinstance(packed, torch.Tensor) or packed.dtype != torch.uint8:
        raise ValueError("DuQuant packed codes must be a uint8 tensor.")
    in_features = _validate_positive_int(in_features, "in_features")
    codes = unpack_codes(packed, in_features)
    return dequantize_affine(codes, delta, zero)


def validate_tensors(
    packed: torch.Tensor,
    delta: torch.Tensor,
    zero: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
) -> None:
    if not isinstance(packed, torch.Tensor) or packed.dtype != torch.uint8:
        raise ValueError("DuQuant packed codes must be a uint8 tensor.")
    if tuple(packed.shape) != (out_features, packed_bytes(in_features)):
        raise ValueError(
            f"DuQuant codes must have shape {(out_features, packed_bytes(in_features))}, got {tuple(packed.shape)}."
        )
    if delta.shape != (out_features,) or delta.dtype != torch.float16:
        raise ValueError(
            f"DuQuant delta must be float16 of shape ({out_features},), got {tuple(delta.shape)} {delta.dtype}."
        )
    if zero.shape != (out_features,) or zero.dtype != torch.int16:
        raise ValueError(
            f"DuQuant zero must be int16 of shape ({out_features},), got {tuple(zero.shape)} {zero.dtype}."
        )
    if not bool(torch.isfinite(delta).all()) or not bool((delta > 0).all()):
        raise ValueError("DuQuant delta must be finite and positive.")
    if in_features % 2 and bool(torch.any((packed[:, -1] >> 4) != 0)):
        raise ValueError("DuQuant packed codes have nonzero padding in the tail high nibble.")
