# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Check CUDA AWQ decode independently of Triton and the package packer."""

import pytest
import torch

from gptqmodel.quantization.awq.modules import dequant


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or dequant.driver is None,
    reason="requires NVIDIA CUDA and CUDA Python bindings",
)
@pytest.mark.parametrize("group,rows", [(32, 96), (64, 128), (128, 384), (49, 49)])
@pytest.mark.parametrize(
    "scale_dtype,dtype",
    [(torch.float16, torch.float16), (torch.float16, torch.bfloat16)]
    + [(s, d) for s in (torch.float16, torch.bfloat16, torch.float32) for d in (torch.float32, torch.float64)],
)
def test_awq_native_decode_tail_and_offset(group, rows, scale_dtype, dtype):
    with torch.cuda.stream(torch.cuda.Stream()):
        codes = torch.randint(0, 16, (rows, 40), device="cuda", dtype=torch.int32)
        zeros = torch.randint(0, 16, (rows // group, 40), device="cuda", dtype=torch.int32)
        scales = torch.randn(1 + zeros.numel(), device="cuda", dtype=scale_dtype)[1:].view_as(zeros)

        def pack(values):
            lanes = values.view(-1, 5, 8)
            return sum(lanes[:, :, j] << (4 * i) for i, j in enumerate((0, 2, 4, 6, 1, 3, 5, 7)))

        expected = (codes - zeros.repeat_interleave(group, 0)).to(
            torch.float64 if dtype == torch.float64 else torch.float32
        ) * scales.repeat_interleave(group, 0)
        actual = dequant.awq_dequantize(pack(codes), scales, pack(zeros), output_dtype=dtype)
        torch.testing.assert_close(actual, expected.to(dtype), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
def test_awq_dequant_falls_back_without_cuda_bindings(monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setattr(dequant, "driver", None)
    q = torch.full((64, 5), 0x11111111, dtype=torch.int32, device="cuda")
    z = torch.zeros((2, 5), dtype=torch.int32, device="cuda")
    s = torch.arange(80, dtype=torch.float16, device="cuda").reshape(2, 40)
    actual = dequant.awq_dequantize(q, s, z)
    torch.testing.assert_close(actual, s.repeat_interleave(32, dim=0), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_awq_and_paro_shared_fallback_rounding(monkeypatch, dtype):
    pytest.importorskip("triton")
    from gptqmodel.quantization.paro.modules import dequant as paro

    monkeypatch.setattr(dequant, "driver", None)
    monkeypatch.setattr(paro, "driver", None)
    q = torch.full((64, 5), 0x77777777, dtype=torch.int32, device="cuda")
    z = torch.zeros((2, 5), dtype=torch.int32, device="cuda")
    s = torch.linspace(0.1, 1.5, 80, dtype=torch.float16, device="cuda").reshape(2, 40)
    expected = 7 * s.to(dtype).repeat_interleave(32, dim=0)
    full = dequant.awq_dequantize(q, s, z, output_dtype=dtype)
    tile = paro.paro_dequantize(q, s, z, dtype=dtype, col_start=8, col_stop=32)
    torch.testing.assert_close(full, expected, rtol=0, atol=0)
    torch.testing.assert_close(tile, expected[:, 8:32].half().to(dtype), rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("operand", ["weight", "scales", "zeros", "all"])
def test_paro_decode_logical_views(monkeypatch, fallback, operand):
    from gptqmodel.quantization.paro.modules import dequant as paro

    if fallback:
        pytest.importorskip("triton")
        monkeypatch.setattr(paro, "driver", None)
    elif paro.driver is None or torch.version.hip is not None or torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires native SM80+ decoder")
    args = {
        "weight": torch.full((64, 5), 0x22222222, dtype=torch.int32, device="cuda"),
        "scales": torch.arange(80, dtype=torch.float16, device="cuda").reshape(2, 40),
        "zeros": torch.full((2, 5), 0x11111111, dtype=torch.int32, device="cuda"),
    }
    expected = args["scales"].repeat_interleave(32, dim=0)[:, 8:32]
    for key in args:
        if operand in (key, "all"):
            args[key] = torch._neg_view(-args[key])
    tile = paro.paro_dequantize(args["weight"], args["scales"], args["zeros"], col_start=8, col_stop=32)
    torch.testing.assert_close(tile, expected, rtol=0, atol=0)
