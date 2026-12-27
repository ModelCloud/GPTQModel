# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_nfx import cpu


pytestmark = pytest.mark.skipif(not cpu.available(), reason="NFX CPU C++ toolchain unavailable")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("force_scalar", [False, True])
def test_nfx_native_cpu_reads_logical_negative_activation_and_bias(dtype, force_scalar):
    weight = torch.arange(16 * 64, dtype=dtype).reshape(16, 64) / 1024
    bias = torch._neg_view(torch.arange(16, dtype=dtype))
    layer = cpu.NfxCpuLinear.from_weight(weight, bias, force_scalar=force_scalar).eval()
    x = torch._neg_view(torch.ones(1, 64, dtype=dtype))
    assert x.is_neg() and x.is_contiguous() and layer.bias.is_neg()
    with torch.inference_mode():
        torch.testing.assert_close(layer(x), x @ weight.T + bias, rtol=0, atol=0)
    assert layer.bias.is_neg()
