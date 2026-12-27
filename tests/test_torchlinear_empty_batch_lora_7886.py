# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""An empty batch must still backpropagate through the adapter (#7886).

The empty-batch fast path (#7834) skipped weight decoding, but it also skipped
the adapter, so a LoRA layer's trainable operands were disconnected from the
graph. A zero-row batch is valid -- an expert that received no tokens -- and
must yield a zero gradient rather than a ``RuntimeError``.
"""

import pytest
import torch

from gptqmodel.adapter.adapter import Lora
from gptqmodel.nn_modules.qlinear.torch import TorchLinear


def _layer(adapter):
    layer = TorchLinear(
        bits=4, group_size=32, desc_act=False, sym=True,
        in_features=32, out_features=32, bias=False, compile=False,
    )
    layer.post_init()
    layer.adapter = adapter
    return layer


@pytest.mark.parametrize("shape", [(0, 32), (2, 0, 32), (1, 0, 3, 32)])
def test_empty_batch_keeps_the_adapter_in_the_graph(shape):
    a = torch.ones(32, 1, requires_grad=True)
    b = torch.ones(1, 32, requires_grad=True)
    layer = _layer(Lora(rank=1, lora_A=a, lora_B=b))

    out = layer(torch.empty(shape))
    assert tuple(out.shape) == (*shape[:-1], 32)
    assert out.requires_grad

    out.sum().backward()
    assert a.grad is not None and torch.count_nonzero(a.grad) == 0
    assert b.grad is not None and torch.count_nonzero(b.grad) == 0


def test_empty_batch_without_an_adapter_still_returns_an_empty_output():
    layer = _layer(None)
    out = layer(torch.empty(0, 32))
    assert tuple(out.shape) == (0, 32)
