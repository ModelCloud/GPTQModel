# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""#10602: Paro empty batches keep every trainable operand in the graph."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.nn_modules.qlinear.paro import ParoLinear
from gptqmodel.nn_modules.qlinear.paro_triton import ParoTritonLinear
from tests.test_paro_training_gradients_4958 import (
    IN_FEATURES,
    OUT_FEATURES,
    _make_paro_module,
)


PARO_OPERANDS = ("bias", "theta", "channel_scales", "scales")
TRITON_OPERANDS = ("bias", "theta", "channel_scales")

CASES = [
    ("paro_cpu", ParoLinear, "cpu", torch.float32, PARO_OPERANDS),
    pytest.param(
        "paro_cuda",
        ParoLinear,
        "cuda",
        torch.float16,
        PARO_OPERANDS,
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    ),
    pytest.param(
        "paro_triton_cuda",
        ParoTritonLinear,
        "cuda",
        torch.float16,
        TRITON_OPERANDS,
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    ),
]


def _make_layer(cls, device, dtype):
    if cls is ParoTritonLinear:
        pytest.importorskip("triton")
        ok, error = cls.validate_once()
        if not ok:
            pytest.skip(f"ParoTritonLinear is unavailable: {error}")
    return _make_paro_module(cls, device, dtype)


def _assert_zero_gradient(tensor: torch.Tensor) -> None:
    assert tensor.grad is not None
    assert tensor.grad.shape == tensor.shape
    assert tensor.grad.dtype == tensor.dtype
    assert torch.count_nonzero(tensor.grad) == 0


class CountingAdapter:
    def __init__(self):
        self.calls = 0

    def apply(self, *, x, out):
        self.calls += 1
        return out


@pytest.mark.parametrize("_name,cls,device,dtype,operand_names", CASES)
def test_empty_batch_keeps_trainable_operands_in_graph(
    _name, cls, device, dtype, operand_names
):
    layer = _make_layer(cls, device, dtype)
    layer.train()
    for name in operand_names:
        getattr(layer, name).requires_grad_(True)

    x = torch.empty(
        (2, 0, IN_FEATURES),
        device=device,
        dtype=dtype,
        requires_grad=True,
    )
    out = layer(x)

    assert out.shape == (2, 0, OUT_FEATURES)
    assert out.dtype == dtype
    assert out.device == x.device
    assert out.requires_grad

    out.float().sum().backward()

    for name in operand_names:
        _assert_zero_gradient(getattr(layer, name))
    assert x.grad is not None
    assert x.grad.shape == x.shape
    assert torch.count_nonzero(x.grad) == 0


@pytest.mark.parametrize("_name,cls,device,dtype,operand_names", CASES)
def test_nonempty_batch_control_keeps_operand_gradients(
    _name, cls, device, dtype, operand_names
):
    layer = _make_layer(cls, device, dtype)
    layer.train()
    for name in operand_names:
        getattr(layer, name).requires_grad_(True)

    x = torch.randn(
        (2, 3, IN_FEATURES),
        device=device,
        dtype=dtype,
        requires_grad=True,
    )
    out = layer(x)
    out.float().sum().backward()

    for name in operand_names:
        operand = getattr(layer, name)
        assert operand.grad is not None
        assert operand.grad.shape == operand.shape
    assert x.grad is not None
    assert x.grad.shape == x.shape
    assert torch.count_nonzero(x.grad) > 0


@pytest.mark.parametrize("_name,cls,device,dtype,operand_names", CASES)
def test_empty_batch_applies_adapter_once(
    _name, cls, device, dtype, operand_names
):
    layer = _make_layer(cls, device, dtype)
    adapter = CountingAdapter()
    layer.adapter = adapter
    x = torch.empty((2, 0, IN_FEATURES), device=device, dtype=dtype)

    out = layer(x)

    assert out.shape == (2, 0, OUT_FEATURES)
    assert adapter.calls == 1
