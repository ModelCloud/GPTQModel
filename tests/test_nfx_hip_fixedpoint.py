# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exact-digit NF57 prefill on the measured RDNA4 GPU."""

import pytest
import torch

from gptqmodel_nfx.hip import NfxHipLinear, available


pytestmark = pytest.mark.skipif(
    not available() or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1201",
    reason="requires gfx1201 ROCm",
)


@pytest.mark.parametrize("rows", [256, 1024])
def test_exact_digits_and_native_fallback(monkeypatch, rows):
    pytest.importorskip("triton")
    from gptqmodel_nfx import _hip_fixedpoint

    torch.manual_seed(7639)
    dtype = torch.float64
    weight = torch.randn(4096, 4096, dtype=dtype)
    # Opposite terms cancel exactly. A single low bit survives at 2**-80.
    high = float.fromhex("0x1.fffffffffffffp+3")
    small = float.fromhex("0x1.0000000000001p-28")
    weight[0].zero_()
    weight[0, :4] = torch.tensor([high, small, -high, -(2.0**-28)], dtype=dtype)
    bias = torch.randn(4096, dtype=dtype)
    bias[0] = 0
    layer = NfxHipLinear.from_weight(weight, bias, device="cuda")
    weight = weight.cuda()
    x = torch.randn(rows, 4096, dtype=dtype, device="cuda")
    x[0].zero_()
    x[0, :4] = 1
    x[1].zero_()
    x[1, -1] = -1
    calls = []
    fixed = _hip_fixedpoint.linear

    def observed(layer, x):
        calls.append(x.shape)
        return fixed(layer, x)

    monkeypatch.setattr(_hip_fixedpoint, "linear", observed)
    actual = layer(x)
    assert calls == [(rows, 4096)]
    assert actual[0, 0].item() == 2.0**-80
    assert torch.equal(actual[1], -weight[:, -1] + layer.bias)
    expected = torch.nn.functional.linear(x, weight, layer.bias)
    assert ((actual - expected).norm() / expected.norm()).item() < 5e-15
    assert torch.equal(layer.decode().view(torch.int64), weight.view(torch.int64))

    # Place a special value at the very end of the activation grid.
    for special in (float("nan"), float("inf"), 2.0**-1074, 2.0**600):
        x[-1, -1] = special
        actual = layer(x)
        # Native dot-product order loses the residual in this probe. Verify
        # that an exceptional row triggers fallback for the whole result.
        native = torch.nn.functional.linear(x, weight[:128], layer.bias[:128])
        torch.testing.assert_close(actual[:, :128], native, equal_nan=True, rtol=1e-14, atol=1e-13)
        assert actual[0, 0] == native[0, 0]

    # Preserve gradients through the ordinary PyTorch forward.
    count = len(calls)
    x[-1, -1] = 0
    layer(x.requires_grad_()).sum().backward()
    assert len(calls) == count
    torch.testing.assert_close(x.grad, weight.sum(dim=0).expand_as(x))

    # A wide exponent in the last weight panel also recomputes the first panel.
    weight[-1, -1] = 2.0**600
    wide_layer = NfxHipLinear.from_weight(weight, bias, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = wide_layer(x.detach())
    torch.cuda.current_stream().wait_stream(stream)
    assert actual[0, 0] == native[0, 0]
    torch.testing.assert_close(actual[:, -1], torch.nn.functional.linear(x, weight[-128:], layer.bias[-128:])[:, -1])
