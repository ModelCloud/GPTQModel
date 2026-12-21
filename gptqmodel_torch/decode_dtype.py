# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Shared scale-range and precision checks for packed weight decoders."""

from contextlib import nullcontext

import torch


def scale_magnitude_extremes(scales: torch.Tensor) -> torch.Tensor:
    """Return ``[max |scale|, min nonzero |scale|]`` as a host tensor.

    Every range check below only needs these two values: rounding to a
    floating dtype is monotone, so the largest magnitude decides overflow (of
    the scale and of ``scale * (2**bits - 1)``) and the smallest nonzero
    magnitude decides whether a scale flushes to zero. One device pass and one
    host transfer answer every dtype, instead of a full-tensor reduction and a
    sync per dtype. A NaN scale propagates into the maximum and fails every
    dtype, exactly like the elementwise check. Without a nonzero scale the
    second entry is ``inf``, which never flushes; an empty tensor fits every
    dtype.
    """

    if scales.numel() == 0:
        return torch.tensor((0.0, float("inf")), dtype=scales.dtype)
    magnitude = scales.detach().abs()
    largest = magnitude.amax()
    smallest = magnitude.masked_fill(magnitude <= 0, float("inf")).amin()
    # These are checkpoint-range facts. Stacking FP16 extrema under CPU
    # BF16 autocast can fail before the activation-independent check runs.
    device_type = scales.device.type
    ctx = torch.autocast(device_type, enabled=False) if torch.is_autocast_enabled(device_type) else nullcontext()
    with ctx:
        return torch.stack((largest, smallest)).cpu()


def extremes_fit_dtype(extremes: torch.Tensor, bits: int, dtype: torch.dtype) -> bool:
    """Whether scales with these :func:`scale_magnitude_extremes` decode in ``dtype``."""

    span = (1 << bits) - 1
    largest, smallest = extremes.to(dtype).unbind()
    return bool(
        largest.isfinite()
        & (largest * span).isfinite()
        & ~((extremes[1] > 0) & (smallest == 0))
    )


def decode_dtype_for_extremes(
    extremes: torch.Tensor, scale_dtype: torch.dtype, bits: int
) -> torch.dtype:
    """Range-safe decode dtype for scales of ``scale_dtype`` with these extremes."""

    candidate = scale_dtype if scale_dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32
    if extremes_fit_dtype(extremes, bits, candidate):
        return candidate
    if extremes_fit_dtype(extremes, bits, torch.float32):
        return torch.float32
    return torch.float64


_HALF_DTYPES = (torch.float16, torch.bfloat16)
_EXACT_SCALE_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def scales_exact_in_dtype(scales: torch.Tensor, dtype: torch.dtype) -> bool:
    """Whether every stored scale value round-trips through ``dtype`` exactly.

    A range-only check accepts a cast that rounds a stored scale (for example
    an FP32 scale with more mantissa bits than BF16, or a BF16 scale in the
    FP16 subnormal range). Decoding in that dtype would lose checkpoint
    precision before any wider reduction can help. ``None``, empty and meta
    scales have no values to round and therefore fit every dtype.
    """

    if not isinstance(scales, torch.Tensor) or scales.numel() == 0 or scales.device.type == "meta":
        return True
    if scales.dtype == dtype:
        return True
    if dtype == torch.float32 and scales.dtype in (torch.float16, torch.bfloat16, torch.float32):
        return True
    if dtype == torch.float64 and scales.dtype in _EXACT_SCALE_DTYPES:
        return True
    return bool(torch.equal(scales.to(dtype).to(scales.dtype), scales))


def minimum_decode_dtype(
    scale_dtype: torch.dtype | None,
    activation_dtype: torch.dtype | None,
    scales_exact=None,
) -> torch.dtype:
    """Smallest decode dtype that preserves the activation and scale values.

    A wide activation decodes in its own dtype. A half activation decodes in
    its own dtype only when the stored scale values round-trip through it
    exactly; otherwise it promotes to FP32. ``scales_exact`` is a callable
    ``(dtype) -> bool`` supplied by the caller so a compiled graph can read a
    precomputed answer instead of scanning the scales.
    """

    if scale_dtype == torch.float64 or activation_dtype == torch.float64:
        return torch.float64
    if activation_dtype is None:
        return scale_dtype if scale_dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float32
    if activation_dtype == torch.float32:
        return torch.float32
    if activation_dtype in _HALF_DTYPES:
        if scale_dtype is None or scale_dtype == activation_dtype:
            return activation_dtype
        if scale_dtype in (torch.float16, torch.bfloat16, torch.float32):
            exact = True if scales_exact is None else scales_exact(activation_dtype)
            return activation_dtype if exact else torch.float32
        return torch.float32
    return activation_dtype


def range_safe_decode_dtype(candidate: torch.dtype, bits: int, range_fits) -> torch.dtype:
    """Promote ``candidate`` when the decoded weight grid does not fit it."""

    if candidate == torch.float64:
        return torch.float64
    if range_fits(candidate):
        return candidate
    if candidate == torch.float32:
        return torch.float64
    if range_fits(torch.float32):
        return torch.float32
    return torch.float64


def decode_dtype_for_activation(
    scales: torch.Tensor,
    scale_dtype: torch.dtype,
    bits: int,
    activation_dtype: torch.dtype | None,
    *,
    extremes: torch.Tensor | None = None,
) -> torch.dtype:
    """Range- and precision-safe decode dtype for one activation dtype."""

    if activation_dtype is None:
        if extremes is None:
            extremes = scale_magnitude_extremes(scales)
        return decode_dtype_for_extremes(extremes, scale_dtype, bits)
    candidate = minimum_decode_dtype(
        scale_dtype,
        activation_dtype,
        lambda dtype: scales_exact_in_dtype(scales, dtype),
    )
    if candidate == torch.float64:
        return torch.float64
    if extremes is None:
        extremes = scale_magnitude_extremes(scales)
    return range_safe_decode_dtype(
        candidate,
        bits,
        lambda dtype: extremes_fit_dtype(extremes, bits, dtype),
    )


def decode_dtypes_for_activations(
    scales: torch.Tensor,
    scale_dtype: torch.dtype,
    bits: int,
    activation_dtypes,
) -> dict[torch.dtype, torch.dtype]:
    """Resolve the decode dtype for several activation dtypes with one scale scan."""

    activation_dtypes = tuple(activation_dtypes)
    if not isinstance(scales, torch.Tensor) or scales.numel() == 0 or scales.device.type == "meta":
        return {
            dtype: minimum_decode_dtype(scale_dtype, dtype, lambda _dtype: True)
            for dtype in activation_dtypes
        }

    exact_cache = {}

    def exact(dtype: torch.dtype) -> bool:
        if dtype not in exact_cache:
            exact_cache[dtype] = scales_exact_in_dtype(scales, dtype)
        return exact_cache[dtype]

    candidates = {
        dtype: minimum_decode_dtype(scale_dtype, dtype, exact)
        for dtype in activation_dtypes
    }
    extremes = None
    if any(candidate != torch.float64 for candidate in candidates.values()):
        extremes = scale_magnitude_extremes(scales)
    return {
        dtype: (
            torch.float64
            if candidate == torch.float64
            else range_safe_decode_dtype(
                candidate,
                bits,
                lambda target: extremes_fit_dtype(extremes, bits, target),
            )
        )
        for dtype, candidate in candidates.items()
    }


__all__ = [
    "decode_dtype_for_activation",
    "decode_dtype_for_extremes",
    "decode_dtypes_for_activations",
    "extremes_fit_dtype",
    "minimum_decode_dtype",
    "range_safe_decode_dtype",
    "scale_magnitude_extremes",
    "scales_exact_in_dtype",
]
