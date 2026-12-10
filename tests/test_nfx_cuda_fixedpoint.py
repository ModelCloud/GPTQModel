# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CUDA NF57 fixed-point prefill numerical and stream boundaries."""

import pytest
import torch

from gptqmodel_nfx.cuda import NfxCudaLinear, available


pytestmark = pytest.mark.skipif(
    not available() or tuple(map(int, (torch.version.cuda or "0.0").split(".")[:2])) < (13, 4),
    reason="CUDA 13.4+ required",
)


def test_fixedpoint_prefill_dynamic_range_and_special_values():
    from gptqmodel_nfx._cuda_fixedpoint import _module

    # This shape takes the fixed-point algorithm on Ada with default cuBLAS settings.
    torch.manual_seed(456)
    w = torch.randn(4096, 4096, device="cuda", dtype=torch.float64)
    x = torch.randn(256, 4096, device="cuda", dtype=torch.float64)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for case in ("normal", "opposing_exponents", "nonfinite", "subnormal", "one_hot"):
            if case == "opposing_exponents":
                x[:, ::2] *= 2.0**650
                x[:, 1::2] *= 2.0**-650
                w[:, ::2] *= 2.0**-650
                w[:, 1::2] *= 2.0**650
            elif case == "nonfinite":
                x[0, 0] = float("inf")
                w[0, 0] = 0
                w[1, 1] = float("nan")
                x[1, 2] = -float("inf")
            elif case == "subnormal":
                x.zero_()
                w.zero_()
                x[:, 0] = float.fromhex("0x1p-1074")
                w[:, 0] = 1
            elif case == "one_hot":
                # Small selected values share the same row/column scale with
                # huge unused entries, in both activation and weight matrices.
                x.zero_()
                w.zero_()
                x[0, 0] = 1
                w[0, 0], w[0, 1] = 1, 1e200
                x[1, 2], x[1, 3] = 1, 1e200
                w[1, 2] = 1
                x[2, 4], x[2, 5] = 1e200, 1e-200
                w[2, 4], w[2, 5] = 1e-200, 1e200
            result = _module().fixedpoint_mm(x, w)
            if result is None:
                pytest.skip("cuBLAS emulation unavailable with this handle")
            expected = x @ w.T
            if case in ("subnormal", "one_hot"):
                assert torch.equal(result, expected)
            else:
                torch.testing.assert_close(result, expected, rtol=1e-12, atol=5e-12, equal_nan=True)


def test_fixedpoint_prefill_bias_graph_and_autograd():
    dtype = torch.float64
    weight = torch.randn(64, 128, dtype=dtype)
    bias = torch.randn(64, device="cuda", dtype=dtype)
    x = torch.randn(64, 128, device="cuda", dtype=dtype)
    layer = NfxCudaLinear.from_weight(weight, bias, device=x.device, fp64_mode="fixedpoint")
    expected = torch.nn.functional.linear(x, weight.cuda(), bias)
    torch.testing.assert_close(layer(x), expected)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        layer(x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = layer(x)
    graph.replay()
    torch.testing.assert_close(out, expected)
    layer(x.requires_grad_()).sum().backward()
    torch.testing.assert_close(x.grad, weight.cuda().sum(dim=0).expand_as(x))


def test_auto_ada_prefill_dispatch_and_transient_weight(monkeypatch):
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("auto dispatch is specific to Ada")
    pytest.importorskip("triton")
    from gptqmodel_nfx import _nf57_residues

    weight = torch.ones(4096, 4096, dtype=torch.float64)
    weight[0, :3] = torch.tensor([2.0**3, 2.0**-28, -2.0**3], dtype=weight.dtype)
    x = torch.zeros(256, 4096, dtype=weight.dtype, device="cuda")
    x[:, :3] = torch.tensor([2.0**3, 2.0**-28, 2.0**3], dtype=x.dtype)
    layer = NfxCudaLinear.from_weight(weight, device=x.device)
    accepted = []
    implementation = _nf57_residues.residue_linear

    def track(module, inputs):
        result = implementation(module, inputs)
        accepted.append(result is not None)
        return result

    monkeypatch.setattr(_nf57_residues, "residue_linear", track)
    with torch.inference_mode():
        for _ in range(2):
            output = layer(x)
            assert torch.all(output[:, 0] == 2.0**-56)
        assert accepted == [True, True]
        assert set(dict(layer.named_buffers())) == {"packed", "escapes"}
        x[0, 0] = 2.0**-650
        x[1, 0] = float("inf")
        torch.testing.assert_close(layer(x), x @ weight.cuda().T, equal_nan=True)
        assert accepted[-1] is False
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = layer(x)
        graph.replay()
        assert len(accepted) == 3
        torch.testing.assert_close(output, x @ weight.cuda().T, equal_nan=True)


def test_bounded_panels_input_and_bias_gradients():
    # Two output panels, a strided activation, a partial final panel, and
    # escape-table references in both panels.
    k, n = 2048, 1032
    rng = torch.Generator().manual_seed(612)
    w = torch.randn(n, k, generator=rng, dtype=torch.float64)
    w[0, :2] = torch.tensor([2.0**-80, 2.0**80], dtype=w.dtype)
    w[-1, :2] = w[0, :2]
    bias = torch.randn(n, generator=rng, dtype=w.dtype, device="cpu").cuda()
    layer = NfxCudaLinear.from_weight(w, bias, device=bias.device, fp64_mode="native")
    layer.bias.requires_grad_()
    x = torch.randn(64, 2 * k, device=bias.device, dtype=w.dtype)[:, ::2].requires_grad_()
    expected = torch.nn.functional.linear(x, w.cuda(), layer.bias)
    output = layer(x)
    torch.testing.assert_close(output, expected, atol=1e-10, rtol=1e-12)
    scale = torch.randn_like(output, requires_grad=True)
    args = (x, layer.bias)
    grads = torch.autograd.grad(output, args, scale, create_graph=True)
    reference = torch.autograd.grad(expected, args, scale, create_graph=True)
    for observed, target in zip(grads, reference):
        torch.testing.assert_close(observed, target, atol=1e-10, rtol=1e-12)
    higher = torch.autograd.grad(grads[0].sum(), scale)
    higher_reference = torch.autograd.grad(reference[0].sum(), scale)
    torch.testing.assert_close(higher, higher_reference, atol=1e-10, rtol=1e-12)
    tangent = torch.randn_like(x)
    _, jvp = torch.func.jvp(layer, (x,), (tangent,))
    torch.testing.assert_close(jvp, tangent @ w.cuda().T, atol=1e-10, rtol=1e-12)


def test_fixedpoint_strided_destination_preserves_neighbours():
    from gptqmodel_nfx._cuda_fixedpoint import _module, linear

    x = torch.randn(64, 128, device="cuda", dtype=torch.float64)
    w = torch.randn(63, 128, device=x.device, dtype=x.dtype)
    destination = x.new_full((64, 67), 123.0)
    result = _module().fixedpoint_mm(x, w, destination[:, 2:-2])
    if result is None:
        pytest.skip("cuBLAS emulation unavailable for this shape")
    torch.testing.assert_close(result, x @ w.T)
    assert torch.all(destination[:, :2] == 123) and torch.all(destination[:, -2:] == 123)
    with pytest.raises(RuntimeError, match="disjoint"):
        _module().fixedpoint_mm(x, w, x[:, :63])
    with pytest.raises(RuntimeError, match="disjoint"):
        _module().fixedpoint_mm(x, w, torch._neg_view(destination[:, :63]))
    with pytest.raises(RuntimeError, match="resolved"):
        _module().fixedpoint_mm(torch._neg_view(x), w)
    torch.testing.assert_close(linear(torch._neg_view(x), w, None), -(x @ w.T))
    torch.testing.assert_close(linear(x, torch._neg_view(w), None), -(x @ w.T))


def test_wide_digit_projection_and_range_fallback(monkeypatch):
    from gptqmodel_nfx import _cuda_fixedpoint

    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("wide exact digit dispatch requires Ada")
    pytest.importorskip("triton")
    rng = torch.Generator().manual_seed(7639)
    w = torch.randn(8192, 8192, dtype=torch.float64, generator=rng)
    w[0].zero_()
    w[0, 0] = 1
    layer = NfxCudaLinear.from_weight(w, device="cuda")
    dense = w.cuda()
    x = torch.randn(64, 8192, dtype=w.dtype, generator=rng).cuda()
    digit_linear = _cuda_fixedpoint.digit_linear
    accepted = []

    def track(module, value, **kwargs):
        result = digit_linear(module, value, **kwargs)
        accepted.append(result is not None)
        return result

    monkeypatch.setattr(_cuda_fixedpoint, "digit_linear", track)
    with torch.inference_mode():
        y = layer(x)
        if accepted != [True]:
            pytest.skip("this cuBLASLt build has no zero-workspace integer plan")
        torch.testing.assert_close(y, x @ dense.T, atol=7e-12, rtol=1e-12)
        x[0, 0] = 2.0**-650
        x[1, 0] = float("inf")
        y = layer(x)
        assert accepted == [True, False]
        assert y[0, 0].item() == 2.0**-650
        torch.testing.assert_close(y, x @ dense.T, atol=7e-12, rtol=1e-12, equal_nan=True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            layer(x)
        torch.cuda.current_stream().wait_stream(stream)
        calls_before_capture = len(accepted)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = layer(x)
        graph.replay()
        assert len(accepted) == calls_before_capture
        assert captured[0, 0].item() == 2.0**-650


def test_residue_integer_oracle():
    import math
    import random

    pytest.importorskip("triton")
    from gptqmodel_nfx import _nf57_residues as crt

    rng = random.Random(4059)
    integers = [0, 1, -1, (1 << 180) - 1, 1 - (1 << 180)]
    integers += [rng.randrange(-(1 << 179), 1 << 179) for _ in range(128-len(integers))]
    residues = torch.tensor([[(s % p) - 512*p for s in integers] for p in crt._PRIMES],
                            dtype=torch.int32, device="cuda")
    result = torch.empty(128, dtype=torch.float64, device="cuda")
    crt._merge[(1,)](residues, result, 0, 1, 128, 128, crt._PRIMES, crt._INV, crt._BASIS, crt._P)
    expected = [math.ldexp(float(s), -160) for s in integers]
    assert all(abs(a-b) <= math.ulp(b) for a, b in zip(result.tolist(), expected))

    samples = [0., -0., 2.0**-28, -2.0**-28, math.nextafter(16., 0.), -math.nextafter(16., 0.)]
    samples += [math.ldexp(rng.uniform(-1, 1), rng.randint(-18, 3)) for _ in range(128-len(samples))]
    operands = torch.tensor(samples, dtype=torch.float64, device="cuda")
    encoded = torch.empty((25, 128), dtype=torch.int8, device="cuda")
    invalid = torch.zeros(1, dtype=torch.int32, device="cuda")
    crt._encode[(1,)](operands, encoded, invalid, 128, crt._PRIMES, crt._MOD)
    assert invalid.item() == 0
    for p, observed in zip(crt._PRIMES, encoded.tolist()):
        residues = [int(math.ldexp(v, 80)) % p for v in samples]
        assert observed == [r - p if r > p//2 else r for r in residues]
