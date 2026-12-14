# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""The built-in LoRA adapter keeps the kernel activation dtype under autocast."""

import pytest
import torch

from gptqmodel.adapter.adapter import Lora
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT


def _layer(device: torch.device) -> TorchLinear:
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
    layer.adapter = Lora(
        rank=1,
        lora_A=torch.ones(32, 1, dtype=torch.float16),
        lora_B=torch.ones(1, 32, dtype=torch.float16),
    )
    return layer.to(device=device)


@pytest.mark.parametrize(
    "device",
    [
        torch.device("cpu"),
        pytest.param(
            torch.device("cuda"),
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required"
            ),
        ),
    ],
    ids=["cpu", "cuda"],
)
def test_lora_keeps_fp16_output_under_bf16_autocast(device):
    layer = _layer(device)
    x = torch.ones(1, 32, dtype=torch.float16, device=device)

    with torch.inference_mode():
        expected = layer(x)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            actual = layer(x)

    assert expected.dtype is torch.float16
    assert actual.dtype is torch.float16
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_dtype=True)
