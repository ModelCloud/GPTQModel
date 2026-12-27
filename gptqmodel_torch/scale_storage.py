# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Smallest positive storage scale for quantized weight grids."""

from functools import lru_cache

import torch


@lru_cache(maxsize=None)
def scale_storage_floor(dtype: torch.dtype) -> float:
    """Return the smallest positive value representable in ``dtype``.

    A weight grid rounds its group scale to the checkpoint storage dtype.
    Clamping a scale to this value keeps a dead or tiny group storable (nonzero
    and finite) without lifting an ordinary tiny group to an unrelated absolute
    floor such as ``1e-5``.
    """

    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise TypeError(f"scale_storage_floor expects a floating dtype, got {dtype!r}")
    info = torch.finfo(dtype)
    return float(info.smallest_normal) * float(info.eps)
