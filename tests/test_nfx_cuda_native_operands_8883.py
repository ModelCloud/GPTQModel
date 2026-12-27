# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_nfx import cuda
from gptqmodel_nfx.device import NfxDeviceLinear


pytestmark = pytest.mark.skipif(not cuda.available(), reason="NFX needs an NVIDIA device and CUDA toolchain")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("view", ["activation_negative", "bias_negative", "bias_strided"])
def test_nfx_native_cuda_reads_logical_operands(dtype, view):
    weight = torch.arange(16 * 64, dtype=dtype, device="cuda").reshape(16, 64) / 1024
    bias = torch.arange(16, dtype=dtype, device="cuda")
    if view == "bias_negative":
        bias = torch._neg_view(bias)
        assert bias.is_neg() and bias.is_contiguous()
    elif view == "bias_strided":
        bias = torch.arange(32, dtype=dtype, device="cuda")[::2]
        assert bias.stride() == (2,)
    layer = NfxDeviceLinear.from_weight(weight, bias, fp32_mode="native").eval()
    with torch.inference_mode():
        for rows in (1, 64):
            x = torch.ones(rows, 64, dtype=dtype, device="cuda")
            if view == "activation_negative":
                x = torch._neg_view(x)
                assert x.is_neg() and x.is_contiguous()
            torch.testing.assert_close(layer(x), x @ weight.T + bias, rtol=0, atol=0)
    assert layer.bias.stride() == bias.stride()
    assert layer.bias.is_neg() == bias.is_neg()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rows", [1, 64])
def test_nfx_native_cuda_keeps_input_and_bias_gradients(dtype, rows):
    weight = torch.arange(16 * 64, dtype=dtype, device="cuda").reshape(16, 64) / 1024
    bias = torch.arange(16, dtype=dtype, device="cuda") / 16
    layer = NfxDeviceLinear.from_weight(weight, bias, fp32_mode="native").eval()
    layer.bias.requires_grad_(True)
    x = torch.ones(rows, 64, dtype=dtype, device="cuda", requires_grad=True)
    upstream = torch.arange(16, dtype=dtype, device="cuda").expand(rows, -1) / 16
    saved = []

    def capture(tensor):
        saved.append((tensor.dtype, tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(capture, lambda tensor: tensor):
        output = layer(x)
    assert all(dtype not in (torch.float32, torch.float64) for dtype, _ in saved)
    torch.testing.assert_close(output, x @ weight.T + bias, rtol=0, atol=0)
    assert output.requires_grad
    dx, dbias = torch.autograd.grad(output, (x, layer.bias), grad_outputs=upstream)
    torch.testing.assert_close(dx, upstream @ weight, rtol=0, atol=0)
    torch.testing.assert_close(dbias, upstream.sum(0), rtol=0, atol=0)
