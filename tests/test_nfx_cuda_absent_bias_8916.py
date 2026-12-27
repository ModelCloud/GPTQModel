# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_nfx import cuda
from gptqmodel_nfx.device import NfxDeviceLinear


pytestmark = pytest.mark.skipif(not cuda.available(), reason="NFX needs an NVIDIA device and CUDA toolchain")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_nfx_cuda_native_bias_free_uses_no_zero_bias_allocation(dtype):
    weight = torch.arange(16 * 64, dtype=dtype, device="cuda").reshape(16, 64) / 1024
    bias = torch.arange(16, dtype=dtype, device="cuda") / 16
    bare = NfxDeviceLinear.from_weight(weight, fp32_mode="native").eval()
    with_bias = NfxDeviceLinear.from_weight(weight, bias, fp32_mode="native").eval()
    x = torch.ones(1, 64, dtype=dtype, device="cuda")
    expected = x @ weight.T
    with torch.inference_mode():
        bare(x)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            actual = bare(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(with_bias(x), expected + bias, rtol=0, atol=0)
    assert bare.bias is None
    assert "aten::zeros" not in {event.key for event in profile.key_averages()}


def test_nfx_cuda_tuned_nf28_gemv_accepts_absent_bias():
    size = 4096
    weight = torch.eye(size, dtype=torch.float32) * 0.125
    layer = NfxDeviceLinear.from_weight(weight, device="cuda", fp32_mode="native").eval()
    x = torch.arange(size, dtype=torch.float32, device="cuda").reshape(1, size) / 1024
    with torch.inference_mode():
        torch.testing.assert_close(layer(x), x * 0.125, rtol=0, atol=0)
