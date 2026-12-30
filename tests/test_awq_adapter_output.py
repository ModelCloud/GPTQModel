# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear._adapter_output import finish_adapter, finish_awq_output
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear


class _Delta:
    def __init__(self, value):
        self.value = value
        self.calls = 0

    def apply(self, *, x, out):
        self.calls += 1
        self.base_dtype = out.dtype
        return out.float() + x.float() * self.value


def test_bias_and_adapter_round_at_the_backend_boundary():
    x = torch.tensor([1.], dtype=torch.float16, requires_grad=True)
    bias = torch.tensor([-65536.], requires_grad=True)
    base = torch.tensor([65537.000244140625], dtype=torch.float64, requires_grad=True)
    adapter = _Delta(-1.)
    # GEMV adds the bias before rounding. An earlier cast would overflow
    # and deferring the cast past the adapter would yield a nonzero result.
    actual = finish_awq_output(x, base.clone(), adapter, x.dtype, pending_bias=bias)
    assert actual.item() == 0.
    assert adapter.calls == 1
    assert adapter.base_dtype == x.dtype
    actual.sum().backward()
    assert x.grad.item() == -1.
    assert bias.grad.item() == base.grad.item() == 1.

    wide = finish_adapter(x, (base + bias).float(), adapter, output_dtype=x.dtype)
    assert wide.dtype == x.dtype
    assert wide.item() == 2 ** -12
    assert adapter.base_dtype == torch.float32
    assert adapter.calls == 2


@pytest.mark.parametrize("shape", [(1, 64), (2, 17, 64)])
@pytest.mark.parametrize("bias", [False, True])
def test_portable_awq_adapter_selection_keeps_shape_and_gradient(shape, bias):
    layer = AwqTorchLinear(
        bits=4, group_size=32, sym=False, desc_act=False, in_features=64, out_features=64,
        bias=bias, dtype=torch.float16, register_buffers=True,
    )
    layer.scales.fill_(0.5)
    layer.qweight.fill_(0x33333333)
    layer.qzeros.fill_(0x11111111)
    if bias:
        layer.bias.fill_(2)
    layer.post_init()
    x = torch.ones(shape, dtype=torch.float16, requires_grad=True)
    adapter = _Delta(3.)
    for binding, expected in ((None, 64), (adapter, 67), (None, 64)):
        layer.adapter = binding
        result = layer(x)
        torch.testing.assert_close(result, torch.full_like(x, expected + 2 * int(bias)))
        grad, = torch.autograd.grad(result.sum(), x)
        torch.testing.assert_close(grad, torch.full_like(x, expected))
    assert adapter.calls == 1
