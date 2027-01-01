# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bound the W4A FP8 activation packing fallback.

The portable FP8 packer is used when the NVRTC driver is unavailable, the
row width exceeds the native kernel limit, or the device lacks E4M3 tensor
cores.  It used to cast the activation to FP32, materialize an absolute-value
plane for the row scale, and allocate a third plane for the scaled clamp.  It
now reads the infinity norm without an absolute plane and scales, clamps and
casts one private FP32 copy.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.w4a_cuda import _fp8_pack_fallback


_CUDA = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="CUDA required",
)
_MIB = 1024 * 1024


def _peak_bytes(fn) -> int:
    warm = fn()
    del warm
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del result
    return peak


def _bits_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (
        left.dtype == right.dtype
        and left.shape == right.shape
        and torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))
    )


def _reference(x: torch.Tensor):
    xf = x.float()
    scale = xf.abs().amax(-1) / 448.0
    scale = torch.where(scale == 0, 1.0, scale)
    return (xf / scale[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn), scale


@_CUDA
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@torch.inference_mode()
def test_fp8_pack_fallback_matches_oracle(dtype):
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(6111)
    x = (torch.randn((37, 4096), generator=generator, device=device) * 4).to(dtype)
    x[0].zero_()
    x[1, :8] = 1e4
    x[2, :8] = -1e4
    x[3, :8] = 2.0**-20
    x[4, :4] = float("inf")
    x[5, :4] = -float("inf")
    x[6, :4] = float("nan")
    x[7, :4] = -float("nan")
    expected_codes, expected_scale = _reference(x)
    snapshot = x.clone()
    codes, scale = _fp8_pack_fallback(x)
    assert _bits_equal(codes, expected_codes)
    assert _bits_equal(scale, expected_scale)
    assert torch.equal(x.contiguous().view(torch.uint8), snapshot.contiguous().view(torch.uint8))


@_CUDA
@torch.inference_mode()
def test_fp8_pack_fallback_bounds_scratch():
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(6112)
    x = torch.randn((2048, 4096), generator=generator, device=device, dtype=torch.bfloat16)
    expected_codes, expected_scale = _reference(x)
    actual_codes, actual_scale = _fp8_pack_fallback(x)
    assert _bits_equal(actual_codes, expected_codes)
    assert torch.equal(actual_scale, expected_scale)
    del expected_codes, expected_scale, actual_codes, actual_scale

    peak = _peak_bytes(lambda: _fp8_pack_fallback(x))
    # Base peak: 96 MiB (cast, absolute value, quotient and output planes).
    assert peak < 48 * _MIB, (
        f"FP8 pack fallback peaked at {peak / _MIB:.2f} MiB, expected below 48 MiB"
    )
