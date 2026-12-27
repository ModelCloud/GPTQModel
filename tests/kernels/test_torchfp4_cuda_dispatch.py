# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.fp4 import NVFP4Tensor, TorchFP4Linear
from gptqmodel.utils import nvfp4_triton


def _native_layer(dtype, *, bias=None):
    device = torch.device("cuda")
    if NVFP4Tensor is None or not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("TorchAO NVFP4 and NVIDIA CUDA required")
    if not nvfp4_triton.nvfp4_w4a16_available(device):
        pytest.skip("native NVFP4 W4A16 kernel unavailable")
    weight = torch.full((64, 64), 0x22, dtype=torch.uint8, device=device).view(torch.float4_e2m1fn_x2)
    scales = torch.ones((64, 8), dtype=torch.float32, device=device).to(torch.float8_e4m3fn)
    stored_bias = torch.full((64,), bias, dtype=torch.float32, device=device) if bias is not None else None
    return TorchFP4Linear(in_features=128, out_features=64, weight=weight, weight_scale=scales,
                         weight_block_size=16, orig_dtype=dtype, bias=stored_bias).eval()


@pytest.mark.cuda
@pytest.mark.parametrize("shape", [(0, 128), (3, 0, 128)])
@torch.inference_mode()
def test_torchfp4_empty_cuda_input_skips_the_weight_operand(shape, monkeypatch):
    module = _native_layer(torch.bfloat16)
    native = module._native_weight
    weight_calls = []

    def observe():
        weight_calls.append(True)
        return native()

    monkeypatch.setattr(module, "_native_weight", observe)
    x = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
    y = module(x)
    assert y.shape == (*shape[:-1], 64)
    assert y.dtype == x.dtype and y.device == x.device
    assert not weight_calls


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_torchfp4_cuda_uses_the_existing_native_packed_linear(dtype, monkeypatch):
    module = _native_layer(dtype, bias=-2047.75)
    native = nvfp4_triton.nvfp4_w4a16_linear
    calls = []

    def observe(*args, **kwargs):
        calls.append(True)
        return native(*args, **kwargs)

    monkeypatch.setattr(nvfp4_triton, "nvfp4_w4a16_linear", observe)
    x = torch.zeros((16, 128), dtype=dtype, device="cuda")
    x[:, 0] = 2048.0
    output = module(x)
    torch.testing.assert_close(output, torch.full_like(output, 0.25), rtol=0, atol=0)
    assert output.dtype == dtype and calls == [True]


@pytest.mark.cuda
def test_torchfp4_cuda_keeps_the_autograd_fallback(monkeypatch):
    module = _native_layer(torch.float16, bias=-2047.75)
    native = nvfp4_triton.nvfp4_w4a16_linear
    calls = []

    def observe(*args, **kwargs):
        calls.append(True)
        return native(*args, **kwargs)

    monkeypatch.setattr(nvfp4_triton, "nvfp4_w4a16_linear", observe)
    x = torch.zeros((1, 128), dtype=torch.float16, device="cuda")
    x[:, 0] = 2048.0
    x.requires_grad_()
    output = module(x)
    torch.testing.assert_close(output, torch.full_like(output, 0.25), rtol=0, atol=0)
    output.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 64), rtol=0, atol=0)
    assert not calls


@pytest.mark.cuda
@torch.inference_mode()
def test_torchfp4_native_cuda_replays_without_a_host_scale_copy():
    module = _native_layer(torch.bfloat16, bias=-2047.75)
    x = torch.zeros((16, 128), dtype=torch.bfloat16, device="cuda")
    x[:, 0] = 2048.0
    module(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = module(x)
    graph.replay()
    torch.testing.assert_close(output, torch.full_like(output, 0.25), rtol=0, atol=0)
