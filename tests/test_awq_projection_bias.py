# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from unittest.mock import patch

import pytest
import torch

from gptqmodel.nn_modules.qlinear import torch_awq
from gptqmodel_torch.projection_bias import ProjectionBias


def _projection(bias, dtype=torch.float16):
    layer = torch_awq.AwqTorchLinear(
        bits=4, group_size=32, sym=False, desc_act=False, in_features=64, out_features=64,
        bias=bias, dtype=dtype, register_buffers=True,
    )
    layer.projection_bias = ProjectionBias.REQUIRED if bias else ProjectionBias.FORBIDDEN
    layer.scales.fill_(0.5)
    layer.qweight.fill_(0x33333333)
    layer.qzeros.fill_(0x11111111)
    if bias:
        layer.bias.fill_(2)
    layer.post_init()
    return layer.eval()


@pytest.mark.parametrize("rows", [1, 256])
@pytest.mark.parametrize("bias,autocast", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_awq_projection_bias(rows, bias, autocast, dtype):
    layer = _projection(bias, dtype)
    x = torch.arange(rows * 64, dtype=torch.float32).remainder_(4).to(dtype).reshape(64, rows).t().requires_grad_()
    with patch.object(torch_awq, "matmul_fp32_reduce", wraps=torch_awq.matmul_fp32_reduce) as generic:
        with torch.autocast("cpu", enabled=autocast):
            actual = layer(x)
        assert generic.call_count == int(bias or autocast)
    # Every nibble decodes to (3 - 1) * 0.5 = 1.
    torch.testing.assert_close(actual, x.sum(1, keepdim=True).expand(-1, 64) + 2 * int(bias), rtol=0, atol=0)
    actual.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 64))
