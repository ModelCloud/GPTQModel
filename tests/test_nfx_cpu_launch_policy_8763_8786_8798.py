# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_nfx import cpu


pytestmark = pytest.mark.skipif(not cpu.available(), reason="no NFX CPU toolchain")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rows", [1, 64])
def test_cpu_nfx_input_gradient_is_available_at_every_row_count(dtype, rows):
    weight = torch.arange(16 * 64, dtype=dtype).reshape(16, 64) / 1024
    layer = cpu.NfxCpuLinear.from_weight(weight).eval()
    x = torch.ones(rows, 64, dtype=dtype, requires_grad=True)
    actual = layer(x)
    torch.testing.assert_close(actual, x @ weight.T, rtol=0, atol=0)
    assert actual.requires_grad
    actual.sum().backward()
    torch.testing.assert_close(x.grad, weight.sum(0).expand_as(x), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cpu_nfx_normalizes_only_launch_bias_layout(dtype):
    weight = torch.arange(16 * 64, dtype=dtype).reshape(16, 64) / 1024
    state = cpu.NfxCpuLinear.from_weight(weight).state_dict()
    state["bias"] = torch.arange(32, dtype=dtype)[::2]
    layer = cpu.NfxCpuLinear.from_state_dict(state).eval()
    pointer = layer.bias.data_ptr()
    for rows in (64, 1):
        x = torch.ones(rows, 64, dtype=dtype)
        expected = x @ weight.T + state["bias"]
        with torch.inference_mode():
            torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
    assert layer.bias.data_ptr() == pointer
    assert layer.bias.stride() == (2,)
    assert torch.equal(layer.state_dict()["bias"], state["bias"])


def test_nf28_cpu_rectangular_short_prefill_uses_vbmi_panels(monkeypatch):
    native = cpu.load()
    if not native.has_vbmi():
        pytest.skip("native AVX512 VBMI panel kernels required")
    generator = torch.Generator().manual_seed(24)
    weight = torch.randn(1024, 4096, generator=generator) * 0.02
    layer = cpu.NfxCpuLinear.from_weight(weight).eval()
    original = native.linear28
    launches = []

    def observe(*args):
        launches.append(args[-1])
        return original(*args)

    monkeypatch.setattr(native, "linear28", observe)
    with torch.inference_mode():
        for rows in (1, 16):
            x = torch.randn(rows, 4096, generator=generator) * 0.1
            result = layer(x)
            expected = (x.double() @ weight.double().T).float()
            torch.testing.assert_close(result, expected, rtol=1e-4, atol=2e-6)
    assert launches == [False, True]
