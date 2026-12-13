# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear
from gptqmodel.nn_modules.qlinear.torch_fused import TorchFusedLinear


@pytest.mark.parametrize("cls,dtype", [
    (TorchAtenLinear, torch.float16),
    (TorchFusedLinear, torch.float16),
    (TorchFusedLinear, torch.float32),
])
@pytest.mark.parametrize("warmed", [False, True])
def test_cpu_gptq_int4pack_grad_fallback_preserves_activation_precision(cls, dtype, warmed):
    layer = cls(bits=4, group_size=32, sym=True, desc_act=False,
                in_features=32, out_features=32, bias=False,
                register_buffers=True).eval()
    layer.qweight.fill_(0x77777777)
    layer.qzeros.fill_(0x66666666)
    layer.scales.fill_(1)
    layer.g_idx.zero_()
    layer.post_init()
    x = torch.full((1, 32), 1 + 2 ** -10, dtype=dtype, requires_grad=True)
    if warmed:
        with torch.no_grad():
            layer(x.detach())
    expected = x.detach().double().sum().to(dtype).expand(1, 32)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = layer(x)
        assert torch.is_autocast_enabled("cpu")
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    out.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 32), rtol=0, atol=0)
