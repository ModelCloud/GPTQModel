# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Torch reference decode for DeepSeek's FP8 and packed E2M1 FP4 source tensors."""

import torch


_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def decode_e2m1_rows(weight, scale, dtype):
    bits = weight.view(torch.uint8)
    codes = torch.stack((bits & 15, bits >> 4), dim=-1).flatten(-2)
    table = torch.tensor((*_LEVELS, 0., *(-v for v in _LEVELS[1:])), dtype=torch.float32, device=weight.device)
    values = table[codes.long()].unflatten(-1, (-1, 32))
    return (values * scale.float()[..., None]).flatten(-2).to(dtype)


def decode_weight(weight, scale, *, fp4, dtype):
    if fp4:
        return decode_e2m1_rows(weight, scale, dtype)
    values = weight.float().unflatten(0, (-1, 32)).unflatten(-1, (-1, 32))
    return (values * scale.float()[:, None, :, None]).reshape(weight.shape).to(dtype)


def nearest_e2m1(x: torch.Tensor) -> torch.Tensor:
    """E2M1 rounding to nearest, ties to even, with finite saturation."""
    magnitude = x.abs().clamp(max=6.0)
    code = torch.zeros_like(magnitude, dtype=torch.uint8)
    for boundary, code_value, ties_up in (
        (0.25, 1, False), (0.75, 2, True), (1.25, 3, False),
        (1.75, 4, True), (2.5, 5, False), (3.5, 6, True), (5.0, 7, False),
    ):
        code = torch.where(magnitude >= boundary if ties_up else magnitude > boundary, code_value, code)
    values = torch.tensor(_LEVELS, device=x.device)
    return values[code.long()].copysign(x)
