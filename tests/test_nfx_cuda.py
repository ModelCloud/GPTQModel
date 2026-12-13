# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CUDA NF28 (FP32) and NF57 (FP64) decode and inference tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gptqmodel_nfx import cuda as nfx_cuda
from gptqmodel_nfx import nf28, nf57
from gptqmodel_nfx.device import NfxDeviceLinear


pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.version.hip is not None,
        reason="NVIDIA CUDA device is unavailable",
    ),
    pytest.mark.skipif(
        not nfx_cuda.available(), reason="NFX CUDA extension cannot be built here"
    ),
]


_NF28_PATTERNS = (
    0x00000000,  # +0
    0x80000000,  # -0
    0x00000001,  # smallest subnormal
    0x007FFFFF,  # largest subnormal
    0x00800000,  # smallest normal
    0x7F7FFFFF,  # largest finite
    0x7F800000,  # +Inf
    0xFF800000,  # -Inf
    0x7FC00001,  # NaN payload
    0xFFC00002,  # negative NaN payload
    0x3F800000,  # 1.0
    0xBF800000,  # -1.0
    0x00000002,
    0x00800001,
    0x3F800001,
    0x7F000000,
)

_NF57_PATTERNS = (
    0x0000000000000000,
    0x8000000000000000,
    0x0000000000000001,
    0x000FFFFFFFFFFFFF,
    0x0010000000000000,
    0x7FEFFFFFFFFFFFFF,
    0x7FF0000000000000,
    0xFFF0000000000000,
    0x7FF8000000000001,
    0xFFF8000000000002,
    0x3FF0000000000000,
    0xBFF0000000000000,
    0x0000000000000002,
    0x0010000000000001,
    0x3FF0000000000001,
    0x7FE0000000000000,
)


def _codec(dtype: torch.dtype):
    if dtype == torch.float32:
        return nf28, torch.int32, np.uint32
    if dtype == torch.float64:
        return nf57, torch.int64, np.uint64
    raise TypeError(dtype)


def _adversarial(dtype: torch.dtype) -> torch.Tensor:
    patterns = _NF28_PATTERNS if dtype == torch.float32 else _NF57_PATTERNS
    int_dtype = torch.int32 if dtype == torch.float32 else torch.int64
    np_dtype = np.uint32 if dtype == torch.float32 else np.uint64
    bits = torch.from_numpy(np.array(patterns, dtype=np_dtype)).view(int_dtype)
    return bits.view(dtype).reshape(2, 8)


def _forced_escape(dtype: torch.dtype) -> torch.Tensor:
    if dtype == torch.float32:
        tiny, huge = 2.0**-120, 2.0**120
    else:
        tiny, huge = 2.0**-1000, 2.0**1000
    w = torch.ones(2, 8, dtype=dtype)
    w[0, 0] = tiny
    w[0, 1] = huge
    w[1, 6] = -tiny
    w[1, 7] = -huge
    return w


def _decode(weight: torch.Tensor) -> torch.Tensor:
    codec, int_dtype, _ = _codec(weight.dtype)
    packed, escapes, exp_base = codec.encode(weight)
    packed = packed.cuda()
    escapes = escapes.cuda().to(int_dtype)
    n, k = weight.shape
    if weight.dtype == torch.float32:
        return nfx_cuda.decode_fp32(packed, escapes, exp_base, n, k)
    return nfx_cuda.decode_bits(packed, escapes, exp_base, n, k).view(torch.float64)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_decode_random_is_bit_exact(dtype):
    torch.manual_seed(0)
    weight = torch.randn(16, 64, dtype=dtype)
    _, int_dtype, _ = _codec(dtype)
    decoded = _decode(weight)
    assert torch.equal(decoded.cpu().view(int_dtype), weight.view(int_dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_decode_adversarial_is_bit_exact(dtype):
    _, int_dtype, _ = _codec(dtype)
    for weight in (_adversarial(dtype), _forced_escape(dtype)):
        decoded = _decode(weight)
        assert torch.equal(decoded.cpu().view(int_dtype), weight.view(int_dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_decode_handles_escape_table(dtype):
    codec, int_dtype, _ = _codec(dtype)
    weight = _forced_escape(dtype)
    packed, escapes, exp_base = codec.encode(weight)
    # A group with a >15 exponent span must land in the escape table.
    assert escapes.numel() >= 8
    decoded = _decode(weight)
    assert torch.equal(decoded.cpu().view(int_dtype), weight.view(int_dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("mtile", [4, 8, 16])
@pytest.mark.parametrize("m", [1, 3, 5, 8, 17])
def test_linear_matches_dense(dtype, mtile, m):
    torch.manual_seed(1)
    n, k = 32, 64
    weight = torch.randn(n, k, dtype=dtype, device="cuda")
    bias = torch.randn(n, dtype=dtype, device="cuda")
    x = torch.randn(m, k, dtype=dtype, device="cuda")
    layer = nfx_cuda.NfxCudaLinear.from_weight(weight, bias, mtile=mtile)
    y = layer(x)
    ref = x @ weight.T + bias
    tol = 1e-5 if dtype == torch.float32 else 1e-12
    assert torch.allclose(y, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("mtile", [4, 8, 16])
def test_linear_mtile_agrees(mtile):
    torch.manual_seed(2)
    n, k = 24, 32
    weight = torch.randn(n, k, dtype=torch.float32, device="cuda")
    x = torch.randn(7, k, dtype=torch.float32, device="cuda")
    y = nfx_cuda.NfxCudaLinear.from_weight(weight, mtile=mtile)(x)
    ref = x @ weight.T
    assert torch.allclose(y, ref, rtol=1e-5, atol=1e-5)

@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fast_decode_gemm_path_matches_dense(dtype):
    torch.manual_seed(3)
    n, k, m = 32, 64, 40
    weight = torch.randn(n, k, dtype=dtype, device="cuda")
    bias = torch.randn(n, dtype=dtype, device="cuda")
    x = torch.randn(m, k, dtype=dtype, device="cuda")
    layer = nfx_cuda.NfxCudaLinear.from_weight(weight, bias)
    layer.fast = True
    layer.fast_min_rows = 1
    y = layer(x)
    ref = x @ weight.T + bias
    tol = 1e-5 if dtype == torch.float32 else 1e-12
    assert torch.allclose(y, ref, rtol=tol, atol=tol)


def test_linear_without_bias():
    torch.manual_seed(4)
    weight = torch.randn(16, 32, dtype=torch.float32, device="cuda")
    x = torch.randn(2, 32, dtype=torch.float32, device="cuda")
    y = nfx_cuda.NfxCudaLinear.from_weight(weight)(x)
    assert torch.allclose(y, x @ weight.T, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rows", [1, 64])
def test_canonical_linear_propagates_forward_mode_tangents(dtype, rows):
    weight = torch.arange(1024, device="cuda", dtype=dtype).reshape(16, 64) / 1024
    bias = torch.arange(16, device="cuda", dtype=dtype) / 16
    layer = NfxDeviceLinear.from_weight(weight, bias, device="cuda", fp32_mode="native")
    layer.fast_min_rows = 16
    x = torch.ones(rows, 64, dtype=dtype, device="cuda")
    tangent = torch.arange(64, dtype=dtype, device="cuda").expand(rows, -1) / 64
    expected = (x.double() @ weight.double().T + bias.double()).to(dtype)
    expected_tangent = (tangent.double() @ weight.double().T).to(dtype)

    torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
    primal, derivative = torch.func.jvp(layer, (x,), (tangent,))
    torch.testing.assert_close(primal, expected, rtol=0, atol=0)
    torch.testing.assert_close(derivative, expected_tangent, rtol=0, atol=0)


def test_cuda_facade():
    assert nfx_cuda.is_cuda()
    assert nfx_cuda.available()
    assert issubclass(nfx_cuda.NfxCudaLinear, NfxDeviceLinear)


def test_linear_rejects_wrong_dtype():
    weight = torch.randn(8, 16, dtype=torch.float32, device="cuda")
    layer = nfx_cuda.NfxCudaLinear.from_weight(weight)
    with pytest.raises(TypeError):
        layer(torch.randn(1, 16, dtype=torch.float64, device="cuda"))


@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize(
    ("dtype", "width", "tail_power"),
    [
        (torch.float32, 64, 95),
        (torch.float32, 4096, -149),
        (torch.float64, 64, 985),
        (torch.float64, 64, -1074),
    ],
)
def test_canonical_linear_recovers_finite_sum_after_product_overflow(dtype, width, tail_power, with_bias):
    from fractions import Fraction

    maximum = torch.finfo(dtype).max
    columns = 4096 if width == 4096 else 16
    tail = 2.0**tail_power
    weight = torch.zeros((columns, width), dtype=dtype)
    weight[:, 0] = maximum
    weight[:, 1] = -maximum
    weight[:, 2] = tail
    weight[1::2].neg_()
    bias = torch.full((columns,), 2.0 * tail if with_bias else 0.0, dtype=dtype)
    layer = NfxDeviceLinear.from_weight(weight, bias if with_bias else None, device="cuda", fp32_mode="native")
    torch.testing.assert_close(layer.decode().cpu(), weight, rtol=0, atol=0)

    inputs = torch.ones((3, width), dtype=dtype)
    inputs[0, :2] = maximum
    inputs[1, :2] = 0
    inputs[2, :2] = torch.tensor([maximum, 0], dtype=dtype)
    expected = torch.tensor([
        [float(sum(Fraction(float(a)) * Fraction(float(w)) for a, w in zip(row[:3], column[:3]))
               + Fraction(float(b))) for column, b in zip(weight, bias)]
        for row in inputs[:2]
    ], dtype=dtype)
    with torch.inference_mode():
        actual = layer(inputs.cuda()).cpu()
        single = layer(inputs[:1].cuda()).cpu()
    torch.testing.assert_close(actual[:2], expected, rtol=0, atol=0)
    torch.testing.assert_close(single, expected[:1], rtol=0, atol=0)
    assert torch.isposinf(actual[2, ::2]).all()
    assert torch.isneginf(actual[2, 1::2]).all()
