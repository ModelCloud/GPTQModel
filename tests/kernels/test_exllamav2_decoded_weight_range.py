# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.exllamav2 import ExllamaV2Linear
from gptqmodel.nn_modules.qlinear.exllamav2_awq import AwqExllamaV2Linear
from gptqmodel.quantization.awq.utils.packing_utils import pack_awq
from gptqmodel.utils.exllamav2 import ScratchSpace
from gptqmodel.utils.model import gptqmodel_post_init


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="ExLlamaV2 GPTQ and AWQ require NVIDIA CUDA",
)
@pytest.mark.parametrize(
    ("linear", "desc_act", "bias"),
    [
        (ExllamaV2Linear, False, False),
        (ExllamaV2Linear, True, True),
        (AwqExllamaV2Linear, False, False),
        (AwqExllamaV2Linear, False, True),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("scale", [1.0, 32768.0])
def test_exllamav2_decoded_weight_range(linear, desc_act, bias, dtype, scale):
    k, n = 256, 128
    layer = linear(
        bits=4, group_size=128, desc_act=desc_act, sym=False, in_features=k, out_features=n,
        bias=bias, register_buffers=True,
    ).cuda().eval()
    device = layer.scales.device
    rows = torch.arange(k, device=device, dtype=torch.int32)
    cols = torch.arange(n, device=device, dtype=torch.int32)
    groups = rows % 2 if desc_act else rows // 128
    zeros = 5 + (torch.arange(2, device=device)[:, None] + cols[None, :]) % 5
    codes = zeros[groups] + ((rows[:, None] + cols[None, :]) % 7 - 3)
    scales = (torch.tensor([1.0, 0.5], device=device)[:, None] * scale).expand(2, n)
    with torch.no_grad():
        if isinstance(layer, ExllamaV2Linear):
            bits = torch.arange(8, device=device) * 4
            layer.qweight.copy_((codes.reshape(-1, 8, n) << bits[None, :, None]).sum(dim=1))
            layer.qzeros.copy_((zeros.reshape(2, -1, 8) << bits).sum(dim=2))
            layer.g_idx.copy_(groups)
        else:
            qweight, qzeros = pack_awq(codes.to(torch.int32), zeros.to(torch.int32), 4)
            layer.qweight.copy_(qweight)
            layer.qzeros.copy_(qzeros)
        layer.scales.copy_(scales)
        if bias:
            layer.bias.fill_(-32768.0 if scale > 1.0 else -0.5)
        if isinstance(layer, ExllamaV2Linear):
            layer = gptqmodel_post_init(layer, use_act_order=desc_act)
        else:
            layer.post_init(ScratchSpace(layer.scratch_space_fixed(), device))

    x = torch.zeros((129, k), dtype=dtype, device=device)
    x[::2, 3] = 0.25
    x[1::2, 134] = -0.25
    expected = x.double() @ ((codes - zeros[groups]).double() * scales[groups].double())
    if bias:
        expected += layer.bias.double()
    expected = expected.to(dtype)
    with torch.inference_mode():
        for batch in (1, 129):
            actual = layer(x[:batch])
            assert actual.dtype == dtype
            torch.testing.assert_close(actual, expected[:batch], rtol=0, atol=0)
