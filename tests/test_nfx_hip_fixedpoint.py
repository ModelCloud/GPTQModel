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


@pytest.mark.parametrize("rows", [64, 256, 1024])
def test_exact_digits_and_native_fallback(monkeypatch, rows):
    pytest.importorskip("triton")
    from gptqmodel_nfx import _hip_fixedpoint

    if _hip_fixedpoint._panel_mm() is None:
        pytest.skip("zero-workspace hipBLASLt module unavailable")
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
        torch.testing.assert_close(actual[:, :128], native, equal_nan=True, rtol=1e-14, atol=2e-12)
        if rows == 64:
            native = layer.load_kernel().linear57(x, layer.packed, layer.escapes, layer.exp_base, layer.bias, 16, 1)
            torch.testing.assert_close(actual, native, rtol=0, atol=0, equal_nan=True)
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


@pytest.mark.parametrize("size", [4096, 8192])
def test_m512_guarded_and_optional_blas_fallback(monkeypatch, size):
    _check_guarded_and_optional_blas_fallback(monkeypatch, 512, size, size)


@pytest.mark.parametrize(("m", "k", "n"), [
    (64, 8192, 8192), (128, 8192, 4096), (256, 4096, 8192), (1024, 8192, 4096),
])
def test_wide_guarded_prefill(monkeypatch, m, k, n):
    _check_guarded_and_optional_blas_fallback(monkeypatch, m, k, n)


def _check_guarded_and_optional_blas_fallback(monkeypatch, m, k, n):
    pytest.importorskip("triton")
    from gptqmodel_nfx import _hip_fixedpoint
    from gptqmodel_nfx.device import pack_native_weight

    if _hip_fixedpoint._panel_mm() is None:
        pytest.skip("zero-workspace hipBLASLt module unavailable")
    # Repeating a small set of rows preserves the escape table indices while
    # exercising the real 4096/8192 matrix shapes and the final output panel.
    rng = torch.Generator().manual_seed(103)
    rows = torch.randn(16, k, dtype=torch.float64, generator=rng)
    rows[0].fill_(float.fromhex("0x1.fffffffffffffp+3"))
    rows[1].zero_()
    rows[1, :4] = torch.tensor([15.0, float.fromhex("0x1.0000000000001p-28"), -15.0, -2.0**-28],
                               dtype=torch.float64)
    packed, escapes, base = pack_native_weight(rows, "cuda")
    bias = torch.zeros(n, dtype=rows.dtype, device="cuda")
    bias[2::16] = 3
    layer = NfxHipLinear(packed.repeat(n // 16, 1), escapes, base, k, n, rows.dtype, bias)
    x = torch.ones(m, k, dtype=rows.dtype, device="cuda")
    x[0].fill_(float.fromhex("0x1.fffffffffffffp+3"))
    x[1].zero_()
    x[1, -1] = -1
    x[2].zero_()
    x[2, :4] = 1
    independent = torch.nn.functional.linear(x, rows.cuda(), bias[:16])
    actual = layer(x)
    assert torch.equal(actual[1], (-rows[:, -1].cuda() + bias[:16]).repeat(n // 16))
    assert actual[2, 1].item() == 2.0**-80
    expected_high = float.fromhex("0x1.fffffffffffffp+3")**2 * k
    assert actual[0, 0].item() == expected_high
    torch.testing.assert_close(actual[:, -16:], independent, rtol=1e-13, atol=1e-11)

    # Missing library/algorithm and out-of-range values use native FP64
    # arithmetic, even when only the last input row is exceptional.
    native_row = torch.nn.functional.linear(x[2:3], rows.cuda(), bias[:16])[0]
    x[-1, 1] = float("inf")
    actual = layer(x)
    torch.testing.assert_close(actual[2, :16], native_row, rtol=1e-13, atol=1e-12)
    assert actual[-1, 0].isinf()
    x[-1, 1] = 1
    monkeypatch.setattr(_hip_fixedpoint, "_panel_mm", lambda: None)
    actual = layer(x)
    torch.testing.assert_close(actual[:, :16], independent, rtol=1e-13, atol=1e-11)


def test_m64_native_alignment_bias_and_graph():
    dtype = torch.float64
    row = torch.arange(4096, dtype=dtype).remainder(17) - 8
    from gptqmodel_nfx.device import pack_native_weight

    packed, escapes, base = pack_native_weight(row[None], "cuda")
    layer = NfxHipLinear(packed.repeat(4096, 1), escapes, base, 4096, 4096, dtype, fp64_mode="native")
    # An odd storage offset remains contiguous after batch dimensions flatten.
    storage = torch.ones(64 * 4096 + 1, dtype=dtype, device="cuda")
    offset = storage[1:].view(2, 32, 4096)
    assert (layer(offset) == row.sum().item()).all()
    x = offset._neg_view()
    expected = -row.sum().item()
    assert (layer(x) == expected).all()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        layer(x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        value = layer(x)
    graph.replay()
    assert value.shape == x.shape and (value == expected).all()
    bias = torch.ones(8192, dtype=dtype, device="cuda")[::2]._neg_view()
    biased = NfxHipLinear(layer.packed, escapes, base, 4096, 4096, dtype, bias, fp64_mode="native")
    assert (biased(x) == expected - 1).all()
