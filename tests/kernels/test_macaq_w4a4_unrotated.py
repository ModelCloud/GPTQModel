# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear import macaq
from gptqmodel.utils import macaq_triton


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_untransformed_macaq_w4a4_uses_direct_native_quantization(dtype, monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability()[0] < 12:
        pytest.skip("native NVIDIA block-scaled MXFP4 requires Blackwell")
    module = macaq.MacaqTritonLinear(
        bits=4, group_size=32, in_features=4096, out_features=256, bias=True,
        activation_precision="w4a4", rotation="none", pre_mode="none", dtype=dtype,
    ).cuda().eval()
    module.W_packed.fill_(0x22)
    module.W_scales.fill_(123)
    module.bias.fill_(0.0625)
    module.post_init()
    native = macaq_triton.rot_scale_quantize_mxfp4
    rotations = []

    def observe(*args, **kwargs):
        rotations.append(True)
        return native(*args, **kwargs)

    monkeypatch.setattr(macaq_triton, "rot_scale_quantize_mxfp4", observe)
    x = torch.zeros((16, 4096), dtype=dtype, device="cuda")
    x[:, 0] = 0.5
    actual = module(x)
    torch.testing.assert_close(actual, torch.full_like(actual, 0.09375), rtol=0, atol=0)
    assert actual.dtype == dtype and not module._triton_disabled
    assert not rotations
