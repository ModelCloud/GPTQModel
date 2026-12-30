# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Check native BF16 prescale correctness and CUDA local memory use."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.utils.fp8_prescale import _check, _kernel, _layout, driver, fp8_lean_prescale, supported


_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or not supported(torch.device("cuda")),
    reason="Native CUDA prescale requires SM80+ and CUDA Python bindings",
)

_SAFE_EXPONENT = 100
_MIN_ACTIVATION = 1e-3


def _oracle(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent Torch implementation of the prescale arithmetic."""

    factor = 2.0 ** (128 - _SAFE_EXPONENT)
    safe_max = 2.0**_SAFE_EXPONENT
    small_limit = _MIN_ACTIVATION * factor
    xf = x.to(torch.float32)
    magnitude = xf.abs()
    largest = magnitude.amax(dim=1)
    prescale = (largest > safe_max) & (largest < float("inf"))
    small = (magnitude > 0.0) & (magnitude < small_limit)
    mixed = prescale & small.any(dim=1)
    restore = torch.where(prescale, torch.where(mixed, -factor, factor), torch.ones_like(largest))
    scaled = torch.where(prescale[:, None] & small, torch.zeros_like(xf), xf)
    scaled = scaled * torch.where(prescale[:, None], 1.0 / factor, 1.0)
    return scaled.to(torch.bfloat16), restore


@_CUDA
@pytest.mark.parametrize("features", [1, 17, 4096, 14336, 32768])
def test_fp8_lean_prescale_matches_torch_oracle_bitwise(features):
    torch.manual_seed(7 + features)
    rows = 9
    x = torch.randn((rows, features), dtype=torch.bfloat16, device="cuda")
    # Exercise the power-of-two shift boundary, inf/NaN, signed zero and a
    # mixed row whose small terms must be withheld from the GEMM.
    if features >= 6:
        special = torch.tensor(
            [float("inf"), float("nan"), 2.0**127, 2.0**-125, -(2.0**126), 0.0],
            dtype=torch.bfloat16,
            device="cuda",
        )
        x[0, :6] = special
        x[1, 0] = 2.0**127
        x[2, 0] = 2.0**-125
        x[3, :6] = torch.tensor(
            [2.0**119, 2.0**-100, 1.0, -(2.0**120), 2.0**-125, 0.0],
            dtype=torch.bfloat16,
            device="cuda",
        )
    expected_scaled, expected_restore = _oracle(x)
    actual_scaled, actual_restore = fp8_lean_prescale(x, safe_exponent=_SAFE_EXPONENT, min_activation=_MIN_ACTIVATION)
    assert actual_scaled.dtype == torch.bfloat16
    assert actual_scaled.shape == x.shape
    assert actual_restore.dtype == torch.float32
    assert torch.equal(actual_restore, expected_restore)
    nan = torch.isnan(expected_scaled)
    assert torch.equal(torch.isnan(actual_scaled), nan)
    keep = ~nan
    assert torch.equal(
        actual_scaled[keep].view(torch.int16),
        expected_scaled[keep].view(torch.int16),
    )


@_CUDA
def test_fp8_lean_prescale_wide_row_has_no_register_spills():
    x = torch.randn((4, 32768), dtype=torch.bfloat16, device="cuda")
    fp8_lean_prescale(x, safe_exponent=_SAFE_EXPONENT, min_activation=_MIN_ACTIVATION)
    torch.cuda.synchronize()

    _, kernel = _kernel(x.device, *_layout(x))
    attr = driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
    assert _check(driver.cuFuncGetAttribute(attr, kernel)) == 0


@_CUDA
@pytest.mark.parametrize("step", [1, 2])
def test_prescale_offset_and_strided_rows(step):
    with torch.cuda.stream(torch.cuda.Stream()):
        x = torch.randn((8, 8193), dtype=torch.bfloat16, device="cuda")[:, 1::step]
        x[1, :3] = torch.tensor([2.0**126, -0.0, 1.0], device=x.device)
        x[2, :2] = torch.tensor([2.0**126, float("nan")], device=x.device)
        actual = fp8_lean_prescale(x, safe_exponent=_SAFE_EXPONENT, min_activation=_MIN_ACTIVATION)
        torch.testing.assert_close(actual, _oracle(x), rtol=0, atol=0, equal_nan=True)
        assert torch.signbit(actual[0][1, 1])
