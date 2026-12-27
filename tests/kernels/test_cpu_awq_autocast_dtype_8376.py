# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq import TorchAtenAwqLinear
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq import TorchCpuAvx512AwqLinear
from gptqmodel.nn_modules.qlinear.torch_fused_awq import TorchFusedAwqLinear


@pytest.mark.parametrize("cls,dtype,ambient", [
    (TorchAtenAwqLinear, torch.float16, torch.bfloat16),
    (TorchFusedAwqLinear, torch.float16, torch.bfloat16),
    (TorchCpuAvx512AwqLinear, torch.bfloat16, torch.float16),
])
@pytest.mark.parametrize("warmed", [False, True])
def test_unbiased_cpu_awq_grad_fallback_keeps_activation_dtype(cls, dtype, ambient, warmed):
    layer = cls(bits=4, group_size=32, sym=False, desc_act=False, in_features=32,
                out_features=32, bias=False, register_buffers=True).eval()
    layer.qweight.fill_(0x77777777)
    layer.qzeros.fill_(0x66666666)
    layer.scales.fill_(1)
    layer.post_init()
    x = torch.full((1, 32), 1 + 2 ** -10, dtype=dtype, requires_grad=True)
    if warmed:
        with torch.no_grad():
            layer(x.detach())
    # All packed nibbles decode to (7 - 6) * 1.
    expected = x.detach().double().sum().to(dtype).expand(1, 32)
    with torch.autocast("cpu", dtype=ambient):
        actual = layer(x)
        assert torch.is_autocast_enabled("cpu")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 32), rtol=0, atol=0)
