# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CPU `TorchLinear` keeps the activation dtype under ambient autocast (#8278)."""

import pytest
import torch

from gptqmodel.nn_modules.qlinear.torch import TorchLinear


pytestmark = [pytest.mark.cpu]


def _unbiased_layer() -> TorchLinear:
    """A bias-free layer whose decoded weight is exactly 1 in every column."""

    layer = TorchLinear(
        bits=4,
        group_size=32,
        sym=True,
        desc_act=False,
        in_features=32,
        out_features=32,
        bias=False,
        register_buffers=True,
    ).eval()
    layer.qweight.fill_(0x77777777)  # nibble code 15
    layer.qzeros.fill_(0x66666666)  # nibble zero point 6, so (15 - 6) * 1
    layer.scales.fill_(1)
    layer.g_idx.zero_()
    layer.post_init()
    return layer


def test_unbiased_forward_keeps_fp16_under_bf16_autocast():
    layer = _unbiased_layer()
    # 1 + 2**-9 is exact in FP16 and rounds to 1.0 in BF16.
    value = 1.0 + 2.0**-9
    x = torch.full((1, 32), value, dtype=torch.float16)

    with torch.inference_mode():
        expected = layer(x)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = layer(x)

    assert actual.dtype == x.dtype
    assert torch.equal(actual, expected)
    # 32 * (1 + 2**-9) = 32.0625 is exact in FP16; BF16 would round to 32.0.
    assert actual[0, 0].item() == pytest.approx(32.0 * value)
