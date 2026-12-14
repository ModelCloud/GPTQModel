# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CUDA TorchLinear keeps the activation dtype under ambient autocast."""

import pytest
import torch

from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


def test_fp16_forward_stays_fp16_under_bf16_autocast():
    layer = TorchLinear(
        bits=4,
        group_size=32,
        sym=True,
        desc_act=False,
        in_features=32,
        out_features=32,
        bias=False,
        format=FORMAT.GPTQ_V2,
        register_buffers=True,
    ).eval()
    layer.qweight.fill_(0x77777777)
    layer.qzeros.fill_(0x66666666)
    layer.scales.fill_(1)
    layer.g_idx.zero_()
    layer.post_init()
    layer = layer.cuda()
    x = torch.ones(1, 32, dtype=torch.float16, device="cuda")

    with torch.inference_mode():
        expected = layer(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            actual = layer(x)

    assert expected.dtype is torch.float16
    assert actual.dtype is torch.float16
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_dtype=True)
