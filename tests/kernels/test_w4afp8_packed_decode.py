# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.w4a_activation import pack_activation
from gptqmodel.nn_modules.qlinear.w4a_floatx import W4AFP8Linear
from gptqmodel.utils.arch import cuda_capability
from tests.w4a_hardware_marks import CUDA_FP8, FP8_HARDWARE


@pytest.mark.cuda
@CUDA_FP8
@FP8_HARDWARE
@pytest.mark.parametrize("encoded", [False, True])
@torch.inference_mode()
def test_w4afp8_consumes_packed_weights_without_staging(encoded, monkeypatch):
    capability = cuda_capability(torch.device("cuda"))
    if capability not in ((8, 9), (12, 1)):
        pytest.skip("packed dispatch is tuned for Ada and GB10")
    k = n = 4096
    layer = W4AFP8Linear(bits=4, group_size=128, sym=True, desc_act=False,
                        in_features=k, out_features=n, bias=True).cuda().eval()
    layer.qweight.fill_(0x99999999 - 2**32)
    layer.qzeros.fill_(0x77777777)
    layer.scales.fill_(0.03125)
    layer.bias.fill_(0.0625)
    layer.post_init()
    native = layer.fp8_weight_operand
    staging = []

    def observe():
        staging.append(True)
        return native()

    monkeypatch.setattr(layer, "fp8_weight_operand", observe)
    for rows, expected_staging in [(1, []), (32, [True] if capability == (8, 9) else [])]:
        x = torch.zeros((rows, k), device="cuda", dtype=torch.bfloat16)
        x[:, 0] = 0.5
        out = layer(pack_activation(x, "w4afp8") if encoded else x)
        torch.testing.assert_close(out, torch.full_like(out, 0.078125), rtol=0, atol=0)
        assert staging == expected_staging
