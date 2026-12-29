# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded launch scratch for the BF16 FP8 lean prescale kernel.

``fp8_lean_prescale`` launches one Triton program per activation row and
covers up to 32768 input features.  Keeping the whole row's magnitude and
small-term predicate live across both reductions made the 32768-wide variant
spill 160 registers per thread, reserving per-CTA local memory on the device.
The kernel now reduces the small-term predicate to one scalar before the
restore factor is known and recomputes ``small`` from the original vector, and
the launch widens to eight warps for blocks above 4096 elements.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.utils.fp8_lean_triton import (
    TRITON_AVAILABLE,
    _prescale_bf16_rows,
    fp8_lean_prescale,
)


_TRITON_CUDA = pytest.mark.skipif(
    not TRITON_AVAILABLE or not torch.cuda.is_available(),
    reason="Triton CUDA runtime required",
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


@_TRITON_CUDA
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


@_TRITON_CUDA
def test_fp8_lean_prescale_wide_row_has_no_register_spills():
    x = torch.randn((4, 32768), dtype=torch.bfloat16, device="cuda")
    fp8_lean_prescale(x, safe_exponent=_SAFE_EXPONENT, min_activation=_MIN_ACTIVATION)
    torch.cuda.synchronize()

    device_caches = getattr(_prescale_bf16_rows, "device_caches", None)
    if not device_caches:
        pytest.skip("this Triton build does not expose compiled kernel metadata")
    compiled = [kernel for device in device_caches.values() for kernel in device[0].values()]
    assert compiled, "the prescale kernel did not compile"
    spills = [getattr(kernel, "n_spills", 0) for kernel in compiled]
    assert max(spills) == 0, f"prescale kernel spilled {spills} registers"
    warps = [kernel.metadata.num_warps for kernel in compiled]
    assert max(warps) >= 8, f"wide prescale row launched with warps={warps}"
