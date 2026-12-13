# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Shared scale-range checks for packed weight decoders."""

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
