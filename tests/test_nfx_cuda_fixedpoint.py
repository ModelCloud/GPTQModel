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
    import weakref

    from gptqmodel_nfx import _cuda_fixedpoint

    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("auto dispatch is specific to Ada")
    weight = torch.randn(4096, 4096, dtype=torch.float64)
    x = torch.randn(256, 4096, dtype=weight.dtype, device="cuda")
    layer = NfxCudaLinear.from_weight(weight, device=x.device)
    reference = x @ weight.cuda().T
    consumed = []
    linear = _cuda_fixedpoint.linear

    def track_weight(inputs, decoded, bias):
        consumed.append(weakref.ref(decoded))
        return linear(inputs, decoded, bias)

    monkeypatch.setattr(_cuda_fixedpoint, "linear", track_weight)
    with torch.inference_mode():
        layer(x[:64])
        assert not consumed
        for _ in range(2):
            torch.testing.assert_close(layer(x), reference, rtol=1e-12, atol=5e-12)
        assert len(consumed) == 2
        assert all(ref() is None for ref in consumed)
        assert set(dict(layer.named_buffers())) == {"packed", "escapes"}
