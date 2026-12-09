# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Grid rounding must not replace a finite NVFP4 global scale with infinity.

``nvfp4_global_scale`` rounds the FP32 quotient onto the activation tensor's
grid so replay sees the same scale the packer used.  The guard only checked
``rounded > 0``, which is also true for ``inf``: a finite FP32 scale that
overflows the grid dtype replaced the usable FP32 scale and the next consumer
rejected it as non-finite.  Only a positive *finite* rounded value may replace
the FP32 scale.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.quantization.activation_floatx import (
    FP4_E2M1_MAX,
    FP8_E4M3_MAX,
    nvfp4_block_qdq,
    nvfp4_global_scale,
)


FP32_MIN_SUBNORMAL = 2.0**-149


def _raw_scale(amax: float, denominator: float = 4.0) -> float:
    return float(
        torch.tensor(amax, dtype=torch.float32)
        / torch.tensor(FP8_E4M3_MAX * denominator, dtype=torch.float32)
    )


@pytest.mark.parametrize("denominator", [4.0, FP4_E2M1_MAX])
def test_fp16_grid_overflow_keeps_the_finite_fp32_scale(denominator):
    amax = torch.tensor(1e30, dtype=torch.float32)
    raw = _raw_scale(1e30, denominator)
    assert raw > float(torch.finfo(torch.float16).max)
    assert torch.tensor(raw).to(torch.float16).isinf()

    recipe = "least_squares" if denominator == 4.0 else "nvidia"
    scale = nvfp4_global_scale(amax, grid_dtype=torch.float16, recipe=recipe)
    assert torch.isfinite(scale).all()
    assert scale.item() == raw


def test_only_the_overflowing_element_keeps_its_fp32_scale():
    # A representable element still rounds to the grid, an underflowing one
    # keeps the FP32 floor, and only the overflowing one keeps its raw value.
    value = torch.tensor([1.0, 1e30, 2.0**-140], dtype=torch.float32)
    scale = nvfp4_global_scale(value, grid_dtype=torch.float16)

    assert torch.isfinite(scale).all()
    assert scale[0].item() == float(
        torch.tensor(1.0 / (FP8_E4M3_MAX * 4.0), dtype=torch.float16)
    )
    assert scale[1].item() == _raw_scale(1e30)
    assert scale[2].item() == FP32_MIN_SUBNORMAL


def test_overflowing_grid_scale_stays_consumable():
    x = torch.full((1, 16), 1e30, dtype=torch.float32)
    scale = nvfp4_global_scale(x.amax(), grid_dtype=torch.float16)
    assert torch.isfinite(scale).all()
    # The previous behavior surfaced here as "global scale must be positive
    # and finite"; the retained FP32 scale must reach the block quantizer.
    assert torch.isfinite(nvfp4_block_qdq(x, scale)).all()
