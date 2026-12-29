# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bound the transient scratch of the portable NVFP4 / MXFP8 decoders.

``dequant_nvfp4`` and ``dequant_mxfp8`` return a full FP32 dense matrix by
contract.  The old implementations also materialized full-size intermediate
planes: an int64 code tensor, magnitude and sign planes, a repeated block-scale
plane and an expanded E8M0 factor plane.  Both decoders now decode one bounded
row chunk at a time directly into the returned output.

These tests pin:

* bit-exact parity with an independent plain-Torch formula, including signed
  zeros, every E2M1 nibble, NaN block scales and NaN E4M3 codes;
* chunk-boundary independence against a single-chunk run;
* a CUDA peak-allocation bound that the unbounded decoders exceed.
"""

from __future__ import annotations

import pytest
import torch

import gptqmodel.utils.nvfp4_triton as nvfp4_module
from gptqmodel.utils.nvfp4_triton import (
    MXFP8_GROUP,
    NVFP4_GROUP,
    dequant_mxfp8,
    dequant_nvfp4,
)


_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
_MIB = 1024 * 1024


def _nvfp4_oracle(
    packed: torch.Tensor, scales: torch.Tensor, global_scale: float = 1.0
) -> torch.Tensor:
    rows, half_k = packed.shape
    k = half_k * 2
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(rows, k).long()
    magnitude = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        device=packed.device,
        dtype=torch.float32,
    )[codes & 7]
    sign = torch.where((codes & 8) != 0, -1.0, 1.0)
    block = scales.to(torch.float32)[:rows, : k // NVFP4_GROUP]
    value = magnitude * sign * block.repeat_interleave(NVFP4_GROUP, dim=1)
    return value * float(global_scale)


def _mxfp8_oracle(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    rows, k = weight.shape
    byte = scales.view(torch.uint8)[:rows, : k // MXFP8_GROUP].to(torch.float32)
    factor = torch.where(
        byte == 255.0, torch.full_like(byte, float("nan")), torch.exp2(byte - 127.0)
    ).repeat_interleave(MXFP8_GROUP, dim=1)
    return weight.to(torch.float32) * factor


def _assert_bitwise_with_nan(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    actual_nan = torch.isnan(actual)
    expected_nan = torch.isnan(expected)
    assert torch.equal(actual_nan, expected_nan)
    actual_bits = actual.view(torch.int32)
    expected_bits = expected.view(torch.int32)
    assert torch.equal(actual_bits[~actual_nan], expected_bits[~expected_nan])


def _nvfp4_inputs(rows: int, cols: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    packed = torch.randint(0, 256, (rows, cols // 2), device=device, dtype=torch.uint8)
    # Cover every E2M1 nibble, signed zero and the negative sign bit.
    patterns = [0x00, 0x88, 0x07, 0xF7, 0x08, 0x1F, 0xE1, 0xFF]
    for index, byte in enumerate(patterns[: min(rows, len(patterns))]):
        packed[index, 0] = byte
    raw_scales = torch.randint(
        0, 127, (rows, cols // NVFP4_GROUP), device=device, dtype=torch.int32
    ).to(torch.uint8)
    # E4M3 zero, smallest subnormal, one, max finite and NaN.
    raw_scales[0, 0] = 0
    if rows > 1:
        raw_scales[1, 0] = 0x7F
    if rows > 2:
        raw_scales[2, 0] = 0x7E
    return packed, raw_scales.view(torch.float8_e4m3fn)


def _mxfp8_inputs(rows: int, cols: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    raw_weight = torch.randint(0, 256, (rows, cols), device=device, dtype=torch.uint8)
    # 0x7F and 0xFF are E4M3 NaNs.
    raw_weight[0, 0] = 0x7F
    if rows > 1:
        raw_weight[1, 0] = 0xFF
    weight = raw_weight.view(torch.float8_e4m3fn)
    scales = torch.randint(
        119, 135, (rows, cols // MXFP8_GROUP), device=device, dtype=torch.int32
    ).to(torch.uint8)
    scales[0, 0] = 0
    if rows > 1:
        scales[1, 0] = 255
    return weight, scales


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
def test_dequant_nvfp4_matches_independent_oracle(device: str):
    packed, scales = _nvfp4_inputs(7, 256, device)
    global_scale = 0.03125

    actual = dequant_nvfp4(packed, scales, global_scale)
    expected = _nvfp4_oracle(packed, scales, global_scale)
    _assert_bitwise_with_nan(actual, expected)
    assert torch.equal(torch.signbit(actual), torch.signbit(expected))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
def test_dequant_mxfp8_matches_independent_oracle(device: str):
    weight, scales = _mxfp8_inputs(7, 256, device)

    actual = dequant_mxfp8(weight, scales)
    expected = _mxfp8_oracle(weight, scales)
    _assert_bitwise_with_nan(actual, expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
def test_dequant_chunking_matches_single_chunk(monkeypatch, device: str):
    packed, nv_scales = _nvfp4_inputs(9, 256, device)
    weight, mx_scales = _mxfp8_inputs(9, 256, device)

    monkeypatch.setattr(nvfp4_module, "_DEQUANT_SCRATCH_BYTES", 1 << 60)
    direct_nv = dequant_nvfp4(packed, nv_scales, 0.03125)
    direct_mx = dequant_mxfp8(weight, mx_scales)

    # 1 byte forces one row per chunk on this width.
    monkeypatch.setattr(nvfp4_module, "_DEQUANT_SCRATCH_BYTES", 1)
    chunked_nv = dequant_nvfp4(packed, nv_scales, 0.03125)
    chunked_mx = dequant_mxfp8(weight, mx_scales)

    _assert_bitwise_with_nan(chunked_nv, direct_nv)
    _assert_bitwise_with_nan(chunked_mx, direct_mx)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
def test_dequant_nvfp4_preserves_scale_gradients(device: str):
    packed, _ = _nvfp4_inputs(5, 128, device)
    scales = torch.rand(5, 8, dtype=torch.float32, device=device, requires_grad=True)

    output = dequant_nvfp4(packed, scales, 0.03125)
    output.sum().backward()

    reference_scales = scales.detach().clone().requires_grad_(True)
    _nvfp4_oracle(packed, reference_scales, 0.03125).sum().backward()
    assert torch.equal(scales.grad, reference_scales.grad)


def _peak_cuda_bytes(fn) -> int:
    output = fn()
    del output
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    output = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del output
    torch.cuda.empty_cache()
    return peak


@_CUDA
def test_dequant_peak_memory_is_bounded():
    rows = cols = 4096
    packed, nv_scales = _nvfp4_inputs(rows, cols, "cuda")
    weight, mx_scales = _mxfp8_inputs(rows, cols, "cuda")
    # The returned FP32 matrix alone is 64 MiB.  The old decoders peaked at
    # 452 MiB (NVFP4, int64 code plane plus full FP32 temporaries) and 194 MiB
    # (MXFP8, expanded factor plus full FP32 weight copy).
    nv_peak = _peak_cuda_bytes(lambda: dequant_nvfp4(packed, nv_scales, 1.0))
    mx_peak = _peak_cuda_bytes(lambda: dequant_mxfp8(weight, mx_scales))
    assert nv_peak < 112 * _MIB, (
        f"NVFP4 dequant peaked at {nv_peak / _MIB:.1f} MiB; expected bounded chunks"
    )
    assert mx_peak < 96 * _MIB, (
        f"MXFP8 dequant peaked at {mx_peak / _MIB:.1f} MiB; expected bounded chunks"
    )
