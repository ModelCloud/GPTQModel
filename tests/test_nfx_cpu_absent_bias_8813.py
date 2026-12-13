# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_nfx import cpu


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_nfx_cpu_without_bias_uses_no_zero_tensor_launch_operand(dtype):
    if not cpu.available():
        pytest.skip("no NFX CPU toolchain")
    weight = torch.arange(16 * 64, dtype=dtype).reshape(16, 64) / 1024
    absent = cpu.NfxCpuLinear.from_weight(weight).eval()
    bias = torch.arange(16, dtype=dtype) / 32
    present = cpu.NfxCpuLinear.from_weight(weight, bias).eval()
    x = torch.ones(1, 64, dtype=dtype)
    expected = x @ weight.T
    cpu.load()
    with torch.inference_mode(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        actual = absent(x)
        with_bias = present(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(with_bias, expected + bias, rtol=0, atol=0)
    assert "bias" not in absent.state_dict()
    assert all(event.key != "aten::new_zeros" for event in prof.key_averages())
