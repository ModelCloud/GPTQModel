# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear import macaq
from gptqmodel.utils import macaq_triton


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("pre_mode,rows", [("none", 16), ("balance", 512)])
@torch.inference_mode()
def test_untransformed_macaq_w4a4_uses_direct_native_quantization(dtype, pre_mode, rows, monkeypatch):
    if not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability()[0] < 12:
        pytest.skip("native NVIDIA block-scaled MXFP4 requires Blackwell")
    module = macaq.MacaqTritonLinear(
        bits=4, group_size=32, in_features=4096, out_features=256, bias=True,
        activation_precision="w4a4", rotation="none", pre_mode=pre_mode, dtype=dtype,
    ).cuda().eval()
    module.W_packed.fill_(0x22)
    module.W_scales.fill_(123)
    module.bias.fill_(0.0625)
    if pre_mode == "balance":
        if not macaq.macaq_cuda.supported(module.W_packed.device, torch.bfloat16):
            pytest.skip("MACaQ CUDA packer unavailable")
        module.pre_scale.fill_(2.0)
    module.post_init()
    native = macaq_triton.rot_scale_quantize_mxfp4
    rotations = []

    def observe(*args, **kwargs):
        rotations.append(True)
        return native(*args, **kwargs)

    monkeypatch.setattr(macaq_triton, "rot_scale_quantize_mxfp4", observe)
    x = torch.zeros((rows, 4096), dtype=dtype, device="cuda")
    x[:, 0] = 0.25 if pre_mode == "balance" else 0.5
    actual = module(x)
    torch.testing.assert_close(actual, torch.full_like(actual, 0.09375), rtol=0, atol=0)
    assert actual.dtype == dtype and not module._triton_disabled
    assert not rotations


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rounding", ["reference", "rne"])
def test_cuda_prescale_prefill_matches_fp32_multiply_and_bf16_round(monkeypatch, dtype, rounding):
    if not torch.cuda.is_available() or not macaq.macaq_cuda.supported(torch.device("cuda"), torch.bfloat16):
        pytest.skip("MACaQ CUDA packer unavailable")
    # Non-unit scale stride, padded rows and a partial final thread block.
    k = 4128
    x = torch.randn(513, k + 1, device="cuda", dtype=dtype)[:, 1:]
    pre_scale = (torch.rand(2 * k, device="cuda", dtype=dtype) + 0.5)[::2]
    work = (x.float() * pre_scale.float()).bfloat16()
    expected = macaq_triton.quantize_mxfp4(work, rounding=rounding)
    monkeypatch.setattr(macaq_triton, "_quant_mxfp4_kernel", None, raising=False)
    actual = macaq_triton._quantize_transformed_mxfp4(x, pre_scale, None, rounding=rounding)
    for result, reference in zip(actual, expected):
        assert torch.equal(result, reference)
