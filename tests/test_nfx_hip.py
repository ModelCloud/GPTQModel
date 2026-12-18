# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""HIP / ROCm NF28 (FP32) and NF57 (FP64) decode and inference tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gptqmodel_nfx import _ext, nf28, nf57
from gptqmodel_nfx import hip as nfx_hip
from gptqmodel_nfx.device import NfxDeviceLinear


pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.version.hip is None,
        reason="AMD ROCm device is unavailable",
    ),
    pytest.mark.skipif(
        not nfx_hip.available(), reason="NFX HIP extension cannot be built here"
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
    # Build through uint64/uint32 so patterns above 2**63 do not overflow.
    if dtype == torch.float32:
        bits = torch.from_numpy(np.array(_NF28_PATTERNS, dtype=np.uint32).view(np.int32))
    else:
        bits = torch.from_numpy(np.array(_NF57_PATTERNS, dtype=np.uint64).view(np.int64))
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


def _packed(weight: torch.Tensor):
    codec, int_dtype, _ = _codec(weight.dtype)
    packed, escapes, exp_base = codec.encode(weight)
    return packed.cuda(), escapes.cuda().to(int_dtype), exp_base


def _decode_hip(weight: torch.Tensor) -> torch.Tensor:
    packed, escapes, exp_base = _packed(weight)
    n, k = weight.shape
    if weight.dtype == torch.float32:
        return nfx_hip.decode_fp32(packed, escapes, exp_base, n, k)
    return nfx_hip.decode_bits(packed, escapes, exp_base, n, k).view(torch.float64)


def _decode_portable(weight: torch.Tensor) -> torch.Tensor:
    mod = _ext.load()
    packed, escapes, exp_base = _packed(weight)
    n, k = weight.shape
    if weight.dtype == torch.float32:
        return mod.decode28(packed, escapes, exp_base, n, k)
    return mod.decode57_bits(packed, escapes, exp_base, n, k).view(torch.float64)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_decode_random_is_bit_exact(dtype):
    torch.manual_seed(0)
    weight = torch.randn(16, 64, dtype=dtype)
    _, int_dtype, _ = _codec(dtype)
    decoded = _decode_hip(weight)
    assert torch.equal(decoded.cpu().view(int_dtype), weight.view(int_dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_decode_adversarial_is_bit_exact(dtype):
    _, int_dtype, _ = _codec(dtype)
    for weight in (_adversarial(dtype), _forced_escape(dtype)):
        decoded = _decode_hip(weight)
        assert torch.equal(decoded.cpu().view(int_dtype), weight.view(int_dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_decode_handles_escape_table(dtype):
    codec, int_dtype, _ = _codec(dtype)
    weight = _forced_escape(dtype)
    _, escapes, _ = _packed(weight)
    # A group with a >15 exponent span must land in the escape table.
    assert escapes.numel() >= 8
    decoded = _decode_hip(weight)
    assert torch.equal(decoded.cpu().view(int_dtype), weight.view(int_dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_decode_agrees_with_portable(dtype):
    _, int_dtype, _ = _codec(dtype)
    torch.manual_seed(11)
    for weight in (
        torch.randn(16, 64, dtype=dtype),
        _adversarial(dtype),
        _forced_escape(dtype),
    ):
        hip_bits = _decode_hip(weight).cpu().view(int_dtype)
        port_bits = _decode_portable(weight).cpu().view(int_dtype)
        assert torch.equal(hip_bits, port_bits)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("upper,unit", [(False, False), (True, True)])
def test_triangular_matches_dense_solve(dtype, upper, unit):
    n = 16
    torch.manual_seed(2)
    eye = torch.eye(n, device="cuda", dtype=dtype)
    strict = torch.tril(torch.randn(n, n, device="cuda", dtype=dtype) * 0.05, -1)
    if upper:
        strict = strict.t()
    system = strict + eye * 2.0
    if unit:
        system = system - torch.diag(torch.diag(system)) + eye
    rhs = torch.randn(n, 12, device="cuda", dtype=dtype)
    codec, _, _ = _codec(dtype)
    packed, escapes, exp_base = codec.encode(system)
    op = nfx_hip.load().triangular28 if dtype == torch.float32 else nfx_hip.load().triangular57
    got = op(packed, escapes, int(exp_base), rhs, upper, unit)
    expected = torch.linalg.solve_triangular(system, rhs, upper=upper, unitriangular=unit)
    tol = 1e-5 if dtype == torch.float32 else 1e-12
    assert torch.allclose(got, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("upper", [False, True])
def test_triangular_retains_fused_multiply_add_residual(dtype, upper):
    n = 16
    epsilon = torch.finfo(dtype).eps
    system = torch.eye(n, device="cuda", dtype=dtype)
    rhs = torch.zeros((n, 1), device="cuda", dtype=dtype)
    row, first, second = (0, 2, 1) if upper else (2, 0, 1)
    system[row, first] = -1
    system[row, second] = 1 + epsilon
    rhs[first] = 1
    rhs[second] = 1 - epsilon
    # The exact dot product is -eps**2. Rounding the product before adding -1 loses it.
    expected = rhs.clone()
    expected[row] = epsilon**2

    codec, _, _ = _codec(dtype)
    packed, escapes, exp_base = codec.encode(system)
    op = nfx_hip.load().triangular28 if dtype == torch.float32 else nfx_hip.load().triangular57
    result = op(packed, escapes, int(exp_base), rhs, upper, False)

    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_triangular_bf16_matches_float64_oracle():
    from gptqmodel_nfx import nf12

    n = 64
    torch.manual_seed(3)
    eye = torch.eye(n, device="cuda", dtype=torch.bfloat16)
    strict = torch.tril(torch.randn(n, n, device="cuda", dtype=torch.bfloat16) * 0.05, -1)
    system = strict + eye * 2.0
    rhs = torch.randn(n, 8, device="cuda", dtype=torch.bfloat16)
    packed, escapes, exp_base = nf12.codec.encode(system)
    got = nfx_hip.load().triangular12(packed, escapes, int(exp_base), rhs, False, False)
    oracle = torch.linalg.solve_triangular(
        system.double(), rhs.double(), upper=False, unitriangular=False
    )
    relative = ((got.double() - oracle).norm() / oracle.norm()).item()
    assert relative < 1e-2, f"relative={relative}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("mtile", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("m", [1, 3, 5, 8, 17])
def test_linear_matches_dense(dtype, mtile, m):
    torch.manual_seed(1)
    n, k = 32, 64
    weight = torch.randn(n, k, dtype=dtype, device="cuda")
    bias = torch.randn(n, dtype=dtype, device="cuda")
    x = torch.randn(m, k, dtype=dtype, device="cuda")
    layer = nfx_hip.NfxHipLinear.from_weight(weight, bias, mtile=mtile)
    y = layer(x)
    ref = x @ weight.T + bias
    tol = 1e-5 if dtype == torch.float32 else 1e-12
    assert torch.allclose(y, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize(
    "mode,tol", [("native", 1e-12), ("dd", 1e-11)]
)
@pytest.mark.parametrize(
    "m", [1, 2, 3, 7, 13, 31, 64]
)
def test_linear57_modes_match_dense(mode, tol, m):
    torch.manual_seed(5)
    n, k = 24, 128
    weight = torch.randn(n, k, dtype=torch.float64, device="cuda")
    bias = torch.randn(n, dtype=torch.float64, device="cuda")
    x = torch.randn(m, k, dtype=torch.float64, device="cuda")
    layer = nfx_hip.NfxHipLinear.from_weight(weight, bias, fp64_mode=mode)
    y = layer(x)
    ref = x @ weight.T + bias
    assert torch.allclose(y, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize(
    "dtype,mode", [(torch.float32, "auto"), (torch.float64, "auto"), (torch.float64, "dd")]
)
@pytest.mark.parametrize(
    "m", [1, 4, 9, 32]
)
def test_linear_agrees_with_portable(dtype, mode, m):
    torch.manual_seed(7)
    n, k = 32, 128
    weight = torch.randn(n, k, dtype=dtype, device="cuda")
    bias = torch.randn(n, dtype=dtype, device="cuda")
    x = torch.randn(m, k, dtype=dtype, device="cuda")
    packed, escapes, exp_base = _packed(weight)

    mod = _ext.load()
    if dtype == torch.float32:
        ref = mod.linear28(x, packed, escapes, exp_base, bias, 8)
    else:
        ref = mod.linear57(x, packed, escapes, exp_base, bias, 8)

    layer = nfx_hip.NfxHipLinear(
        packed, escapes, exp_base, k, n, dtype, bias, 8, fp64_mode=mode
    )
    y = layer(x)
    tol = 1e-5 if dtype == torch.float32 else 1e-12
    assert torch.allclose(y, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize(
    "dtype,mode", [(torch.float32, "auto"), (torch.float64, "auto"), (torch.float64, "dd")]
)
def test_linear_ragged_batch(dtype, mode):
    torch.manual_seed(9)
    n, k = 48, 256
    weight = torch.randn(n, k, dtype=dtype, device="cuda")
    bias = torch.randn(n, dtype=dtype, device="cuda")
    layer = nfx_hip.NfxHipLinear.from_weight(weight, bias, fp64_mode=mode)
    for m in (1, 2, 3, 5, 7, 11, 17, 23, 40):
        x = torch.randn(m, k, dtype=dtype, device="cuda")
        y = layer(x)
        ref = x @ weight.T + bias
        tol = 1e-5 if dtype == torch.float32 else (1e-12 if mode == "native" else 1e-11)
        assert torch.allclose(y, ref, rtol=tol, atol=tol)


def test_linear_without_bias():
    torch.manual_seed(4)
    weight = torch.randn(16, 32, dtype=torch.float32, device="cuda")
    x = torch.randn(2, 32, dtype=torch.float32, device="cuda")
    y = nfx_hip.NfxHipLinear.from_weight(weight)(x)
    assert torch.allclose(y, x @ weight.T, rtol=1e-5, atol=1e-5)


def test_hip_facade():
    assert nfx_hip.is_hip()
    assert nfx_hip.available()
    assert issubclass(nfx_hip.NfxHipLinear, NfxDeviceLinear)


def test_load_raises_clear_error_without_hip(monkeypatch):
    # Simulate a CUDA-only build: the loader must refuse with a clear message.
    monkeypatch.setattr(nfx_hip._loader, "module", None)
    monkeypatch.setattr(nfx_hip._loader, "error", None)
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(RuntimeError, match="torch.version.hip is None"):
        nfx_hip.load()
    assert nfx_hip.last_error() == "torch.version.hip is None; this is not a ROCm build"


def test_hip_reports_ready():
    # These tests only run on a ROCm build, so the loader guard must pass.
    assert nfx_hip.is_hip()
    assert nfx_hip.last_error() is None


def test_linear_rejects_wrong_dtype():
    weight = torch.randn(8, 16, dtype=torch.float32, device="cuda")
    layer = nfx_hip.NfxHipLinear.from_weight(weight)
    with pytest.raises(TypeError):
        layer(torch.randn(1, 16, dtype=torch.float64, device="cuda"))


def test_flat_plane_gemv_outlier_bounds_and_stream():
    mod = nfx_hip.load()
    # Tag zero selects raw-table entry zero. The last column instead
    # references entry 16, which is outside the one-element table.
    high = torch.zeros(4096, 4096, dtype=torch.uint16, device="cuda")
    mid = torch.zeros_like(high, dtype=torch.uint8)
    mid[:, -1] = 1
    tail = torch.zeros(4096, 2048, dtype=torch.uint8, device="cuda")
    raw = torch.ones(1, dtype=torch.float32, device="cuda").view(torch.int32)
    x = torch.ones(1, 4096, device="cuda")
    bias = torch.arange(4096, dtype=torch.float32, device="cuda")
    with pytest.raises(RuntimeError, match="flat NF28 layout"):
        mod.flat28_gemv(x, high, mid, tail, raw, 63, 65536, bias)
    with pytest.raises(RuntimeError, match="flat NF28 buffer"):
        mod.flat28_gemv(x, high, mid, tail, raw.cpu(), 63, 0, bias)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = mod.flat28_gemv(x, high, mid, tail, raw, 63, 0, bias)
    for value in (1., 2.):
        raw.view(torch.float32).fill_(value)
        graph.replay()
        expected = 4096 * value + bias
        expected[-1] = bias[-1]
        torch.testing.assert_close(y[0], expected, rtol=0, atol=0)


def test_flat_plane_wide_multibank_gemv():
    mod = nfx_hip.load()
    # With first upper tag 1, upper code 2 selects raw entries 4096..8191.
    k, n = 4096, 8192
    high = torch.zeros(k, n, dtype=torch.uint16, device="cuda")
    high[:, -2:] = 2
    mid = torch.zeros(k, n, dtype=torch.uint8, device="cuda")
    mid[:, -1] = 255
    tail = torch.zeros(k, n // 2, dtype=torch.uint8, device="cuda")
    raw = torch.zeros(4097, dtype=torch.float32, device="cuda")
    raw[-1] = -1.
    x = torch.ones(1, k, device="cuda")
    y = mod.flat28_gemv(x, high, mid, tail, raw.view(torch.int32), 63, 65537, None)
    expected = torch.full_like(y, k / 2)
    expected[0, -2] = -k
    expected[0, -1] = 0.
    torch.testing.assert_close(y, expected, rtol=0, atol=0)


def test_tiled_plane_wide_gemv_correction_bounds_and_replay():
    mod = nfx_hip.load()
    k, n = 8192, 4096
    high = torch.zeros(k, n, dtype=torch.uint16, device="cuda")
    mid = torch.zeros(k, n, dtype=torch.uint8, device="cuda")
    tail = torch.zeros(k, n // 2, dtype=torch.uint8, device="cuda")
    id_bytes = k * n // 64
    table = torch.zeros(id_bytes + 256, dtype=torch.uint8, device="cuda")
    ids = table[:id_bytes].view(torch.int16)
    ids[0] = 1
    ids[1] = -1
    corrections = table[id_bytes:].view(torch.int8).reshape(2, 128)
    corrections[1] = -1
    x = torch.zeros(1, k, device="cuda")
    x[0, 0] = 1.
    bias = torch.zeros(n, device="cuda")
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = mod.tiled28_gemv(x, high, mid, tail, table.view(torch.int32), 63, bias)
    for adjustment in (-1, 0):
        corrections[1].fill_(adjustment)
        graph.replay()
        expected = torch.full_like(y, .5)
        expected[:, :16] = .5 * 2 ** (16 * adjustment)
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
