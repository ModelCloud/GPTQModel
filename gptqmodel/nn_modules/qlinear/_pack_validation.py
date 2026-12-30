# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Shared validation for quantization payloads copied into linear buffers."""

from __future__ import annotations

from typing import Any, Optional, Tuple

import torch


def validate_pack_tensor(
    value: Any,
    *,
    context: str,
    field: str,
    shape: Tuple[int, ...],
    dtype: Optional[torch.dtype],
) -> torch.Tensor:
    """Require a materialized strided tensor with the specified shape and dtype."""

    if not isinstance(value, torch.Tensor):
        raise ValueError(
            f"{context}: buffer `{field}` must be a torch.Tensor, "
            f"got {type(value).__name__}."
        )
    if value.is_meta or value.layout != torch.strided:
        raise ValueError(f"{context}: buffer `{field}` must be a materialized strided tensor.")
    if tuple(value.shape) != tuple(shape):
        raise ValueError(
            f"{context}: buffer `{field}` must have shape {tuple(shape)}, "
            f"got {tuple(value.shape)}."
        )
    if dtype is not None and value.dtype != dtype:
        raise ValueError(
            f"{context}: buffer `{field}` must have dtype {dtype}, "
            f"got {value.dtype}."
        )
    return value


def prepare_pack_bias(bias: torch.Tensor, *, context: str, out_features: int) -> torch.Tensor:
    """Validate before narrowing so the comparison cannot discard source values."""
    if not isinstance(bias, torch.Tensor):
        raise ValueError(f"{context}: bias must be a torch.Tensor.")
    if bias.is_meta or bias.layout != torch.strided or not bias.is_floating_point():
        raise ValueError(f"{context}: bias must be a materialized strided floating-point tensor.")
    if tuple(bias.shape) != (out_features,):
        raise ValueError(
            f"{context}: bias must have shape {(out_features,)}, got {tuple(bias.shape)}."
        )
    source = bias.detach().cpu()
    stored = source.float()
    if not torch.equal(stored.double(), source.double()):
        raise ValueError(f"{context}: bias values cannot be stored exactly as float32.")
    if not bool(torch.isfinite(stored).all()):
        raise ValueError(f"{context}: bias must be finite.")
    return stored
