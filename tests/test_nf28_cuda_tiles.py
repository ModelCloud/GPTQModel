# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Check the Ada NF28 representation, compensated dot and exceptional fallback."""

import pytest
import torch

from gptqmodel_nfx import nf28
from gptqmodel_nfx._nf28_planes import prepare_nf28_planes


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability() != (8, 9),
    reason="requires an Ada CUDA device",
)


def test_cuda_tiles_preserve_escape_bits_and_compute_ragged_bias():
    pytest.importorskip("triton")
    from gptqmodel_nfx._nf28_triton import try_linear

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(28)
    weight = torch.randn(128, 192, device=device, generator=gen)
    # Two escaped lanes share one tail byte. Negative exponent adjustments
    # occur on both sides of a 64x64 tile boundary.
    weight[62:66, 63:65] = torch.tensor([2.**-25, -2.**-26], device=device)
    packed, escapes, base = nf28.encode(weight, 57)
    planes = prepare_nf28_planes(packed, escapes, base, *weight.shape)
    assert planes is not None and planes.tag == -2 and planes.wmma_safe
    assert torch.equal(planes.decode().view(torch.int32), weight.view(torch.int32))
    actual, exceptions, saved_base = planes.canonical()
    assert saved_base == base
    assert torch.equal(actual, packed) and torch.equal(exceptions, escapes)

    x = torch.randn(67, 192, device=device, generator=gen)
    bias = torch.randn(256, device=device, generator=gen)[::2]
    y = try_linear(x, planes, bias)
    ref = (x.double() @ weight.double().T + bias.double()).float()
    assert y is not None and y.shape == (67, 128)
    torch.testing.assert_close(y, ref, atol=2.e-5, rtol=2.e-5)

    # An overflow, NaN, infinity, and subnormal exercise the device-side
    # FP32 fallback. Single-product rows have exact FP32 reference values.
    x[:4] = 0.
    x[:4, 0] = torch.tensor([2.**80, float("nan"), float("inf"), 2.**-140], device=device)
    y = try_linear(x, planes)
    torch.testing.assert_close(y[:4], x[:4, :1] * weight[:, 0], equal_nan=True, rtol=0., atol=0.)
    assert try_linear(x.requires_grad_(), planes) is None


def test_cuda_tiles_preserve_nonfinite_payloads():
    pytest.importorskip("triton")
    from gptqmodel_nfx._nf28_triton import try_linear

    device = torch.device("cuda")
    weight = torch.ones(64, 128, device=device)
    patterns = torch.tensor([0x80000000, 0x7f800000, 0x7fc01234, 0xffc05678, 1],
                            device=device, dtype=torch.int64).int()
    weight[0, :5] = patterns.view(torch.float32)
    packed, escapes, base = nf28.encode(weight, 60)
    planes = prepare_nf28_planes(packed, escapes, base, *weight.shape)
    assert planes is not None and not planes.wmma_safe
    assert torch.equal(planes.decode().view(torch.int32), weight.view(torch.int32))
    # Small-batch work reads the packed tiles in FP32, including unsafe weights.
    x = torch.ones(1, 128, device=device)
    result = try_linear(x, planes)
    torch.testing.assert_close(result, x @ weight.T, rtol=0., atol=0., equal_nan=True)


def test_tiny_operands_take_fp32_fallback():
    pytest.importorskip("triton")
    from gptqmodel_nfx import cuda

    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(32)
    w = (1. + torch.rand(64, 128, generator=gen, device=device)) * (2.**-32)
    x = (1. + torch.rand(64, 128, generator=gen, device=device)) * (2.**-32)
    x[0, 1:] = 0.
    module = cuda.NfxCudaLinear.from_weight(w, device=device, fp32_mode="compensated")
    ref = x.double() @ w.double().T
    actual = module(x).double()
    torch.testing.assert_close(actual, ref, atol=0., rtol=3.e-6)
    torch.testing.assert_close(actual[0], ref[0], atol=0., rtol=1.e-7)


def test_tiled_gemv_checks_table_and_replays_bias():
    from gptqmodel_nfx import _ext

    mod = _ext.load()
    # A zero mantissa at base 63 reconstructs +0.5. Replace the first
    # correction ID with a corrupt row to exercise bounded table access.
    high = torch.zeros((4096, 4096), device="cuda", dtype=torch.uint16)
    mid = torch.zeros_like(high, dtype=torch.uint8)
    tail = torch.zeros((4096, 2048), device="cuda", dtype=torch.uint8)
    table = torch.zeros(65536 + 32, device="cuda", dtype=torch.int32)
    table.view(torch.int16)[0] = -1
    x = torch.ones((1, 4096), device="cuda")
    bias = torch.arange(4096, device="cuda", dtype=torch.float32)
    args = (x, high, mid, tail)
    with pytest.raises(RuntimeError, match="single-row FP32 CUDA input"):
        mod.tiled28_gemv(x._neg_view(), high, mid, tail, table, 63, bias)
    with pytest.raises(RuntimeError, match="invalid tiled NF28 layout"):
        mod.tiled28_gemv(x, high[:2048], mid, tail, table, 63, bias)
    with pytest.raises(RuntimeError, match="correction table"):
        mod.tiled28_gemv(*args, table[:-32], 63, bias)
    with pytest.raises(RuntimeError, match="invalid tiled NF28 buffer"):
        mod.tiled28_gemv(*args, table.cpu(), 63, bias)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = mod.tiled28_gemv(*args, table, 63, bias)
    graph.replay()
    torch.testing.assert_close(y[0], 2048 + bias, atol=0, rtol=0)
    bias.neg_()
    graph.replay()
    torch.testing.assert_close(y[0], 2048 + bias, atol=0, rtol=0)
