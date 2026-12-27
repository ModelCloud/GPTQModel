# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#10267: an empty TorchLinear batch keeps trainable scales and bias in the graph.

The empty-batch shortcut skips decoding the dense weight (#7834) and keeps an
adapter connected (#7886). A dense affine layer also connects its trainable
scales and bias, so an expert that received no tokens still yields a
differentiable zero gradient for them instead of dropping the operands from
autograd.
"""

from __future__ import annotations

from unittest import mock

import pytest
import torch

from gptqmodel.adapter.adapter import Lora
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.tritonv2 import TritonV2Linear
from gptqmodel.quantization import FORMAT


DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    ),
]


def _torch_layer(device: str, dtype: torch.dtype = torch.float16) -> TorchLinear:
    layer = TorchLinear(
        bits=4,
        group_size=32,
        sym=False,
        desc_act=False,
        in_features=32,
        out_features=32,
        bias=True,
        format=FORMAT.GPTQ_V2,
        compile=False,
    ).to(device=device, dtype=dtype)
    layer.qweight.fill_(0x11111111)
    layer.qzeros.zero_()
    layer.scales.fill_(1)
    layer.bias.fill_(0.5)
    layer.post_init()
    layer.train()
    return layer


def _triton_layer(training: bool, dtype: torch.dtype = torch.float16) -> TritonV2Linear:
    layer = TritonV2Linear(
        bits=4,
        group_size=32,
        sym=False,
        desc_act=False,
        in_features=32,
        out_features=32,
        bias=True,
        format=FORMAT.GPTQ_V2,
        compile=False,
    ).to(device="cuda", dtype=dtype)
    layer.qweight.fill_(0x11111111)
    layer.qzeros.zero_()
    layer.scales.fill_(1)
    layer.bias.fill_(0.5)
    layer.post_init()
    layer.train(training)
    return layer


def _assert_zero_grad(operand: torch.Tensor) -> None:
    assert operand.grad is not None
    assert operand.grad.shape == operand.shape
    assert torch.count_nonzero(operand.grad) == 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("shape", [(0, 32), (2, 0, 32), (0, 3, 32)])
@pytest.mark.parametrize("x_requires_grad", [True, False])
def test_empty_batch_keeps_scales_and_bias_in_graph(
    device, dtype, shape, x_requires_grad
):
    layer = _torch_layer(device, dtype)
    layer.scales.requires_grad_(True)
    layer.bias.requires_grad_(True)
    x = torch.empty(shape, device=device, dtype=dtype, requires_grad=x_requires_grad)

    with mock.patch.object(
        layer,
        "dequantize_weight",
        side_effect=AssertionError("decoded empty batch"),
    ) as decode:
        out = layer(x)

    assert decode.call_count == 0
    assert out.shape == (*shape[:-1], 32)
    assert out.dtype == dtype
    assert out.device == x.device
    assert out.requires_grad

    out.sum().backward()
    _assert_zero_grad(layer.scales)
    _assert_zero_grad(layer.bias)
    if x_requires_grad:
        assert x.grad is not None
        assert x.grad.shape == x.shape
        assert torch.count_nonzero(x.grad) == 0
    else:
        assert x.grad is None


@pytest.mark.parametrize("device", DEVICES)
def test_empty_batch_keeps_scales_bias_and_adapter_in_graph(device):
    layer = _torch_layer(device)
    layer.scales.requires_grad_(True)
    layer.bias.requires_grad_(True)
    a = torch.ones(32, 1, dtype=torch.float16, device=device, requires_grad=True)
    b = torch.ones(1, 32, dtype=torch.float16, device=device, requires_grad=True)
    layer.adapter = Lora(rank=1, lora_A=a, lora_B=b)
    x = torch.empty((2, 0, 32), device=device, dtype=torch.float16)

    out = layer(x)

    assert out.shape == (2, 0, 32)
    assert out.dtype == x.dtype
    assert out.requires_grad
    out.sum().backward()
    _assert_zero_grad(layer.scales)
    _assert_zero_grad(layer.bias)
    _assert_zero_grad(a)
    _assert_zero_grad(b)


@pytest.mark.parametrize("device", DEVICES)
def test_empty_batch_without_trainable_operands_has_no_graph(device):
    layer = _torch_layer(device)
    x = torch.empty((0, 32), device=device, dtype=torch.float16)

    out = layer(x)

    assert out.shape == (0, 32)
    assert out.dtype == x.dtype
    assert not out.requires_grad


@pytest.mark.parametrize("device", DEVICES)
def test_empty_batch_under_no_grad_has_no_graph(device):
    layer = _torch_layer(device)
    layer.scales.requires_grad_(True)
    layer.bias.requires_grad_(True)
    x = torch.empty((0, 32), device=device, dtype=torch.float16)

    with torch.no_grad():
        out = layer(x)

    assert out.shape == (0, 32)
    assert out.dtype == x.dtype
    assert not out.requires_grad


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_nonempty_batch_control_keeps_scales_and_bias_gradients(device, dtype):
    layer = _torch_layer(device, dtype)
    layer.scales.requires_grad_(True)
    layer.bias.requires_grad_(True)
    x = torch.ones((2, 32), device=device, dtype=dtype, requires_grad=True)

    out = layer(x)
    out.sum().backward()

    assert out.shape == (2, 32)
    assert layer.scales.grad is not None
    assert torch.count_nonzero(layer.scales.grad) != 0
    assert layer.bias.grad is not None
    torch.testing.assert_close(layer.bias.grad, torch.full_like(layer.bias, 2))
    assert x.grad is not None
    assert torch.count_nonzero(x.grad) != 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("x_requires_grad", [True, False])
def test_tritonv2_empty_batch_keeps_scales_and_bias_in_graph(
    training, x_requires_grad
):
    pytest.importorskip("triton")
    layer = _triton_layer(training=training)
    layer.scales.requires_grad_(True)
    layer.bias.requires_grad_(True)
    x = torch.empty(
        (0, 32), device="cuda", dtype=torch.float16, requires_grad=x_requires_grad
    )

    with mock.patch.object(
        layer,
        "dequantize_weight",
        side_effect=AssertionError("decoded empty batch"),
    ) as decode:
        out = layer(x)

    assert decode.call_count == 0
    assert out.shape == (0, 32)
    assert out.dtype == torch.float16
    assert out.requires_grad

    out.sum().backward()
    _assert_zero_grad(layer.scales)
    _assert_zero_grad(layer.bias)
    if x_requires_grad:
        assert x.grad is not None
        assert x.grad.shape == x.shape
        assert torch.count_nonzero(x.grad) == 0
    else:
        assert x.grad is None
