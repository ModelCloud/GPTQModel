# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.tt_blockfloat import TTBlockfloatLinear
from gptqmodel.utils.backend import BACKEND


@pytest.mark.parametrize("axis", ["in", "out"])
@pytest.mark.parametrize("bits", [4, 8])
def test_tt_cpu_recompose_keeps_shared_scales_per_block(axis, bits):
    levels = 1 << (bits - 2)
    offset = 2 * levels - 1
    shape = (32, 64) if axis == "in" else (64, 32)
    codes = (torch.arange(shape[0] * shape[1]) % (2 * offset + 1)).reshape(shape).to(torch.uint8)
    exponents = torch.full((shape[0], shape[1] // 16), -6, dtype=torch.int8)
    exponents[0, 0] = -127
    oracle = torch.ldexp((codes.double() - offset) / levels, exponents.int().repeat_interleave(16, -1)).float()
    if axis == "out":
        oracle = oracle.T
    layer = TTBlockfloatLinear(bits=bits, in_features=64, out_features=32, bias=False,
                               backend=BACKEND.TT_BLOCKFLOAT, dtype=torch.float32, block_axis=axis).eval()
    layer.set_quantized_state(codes, exponents)
    x = torch.ones(1, 64, dtype=torch.float32)
    with torch.inference_mode(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        weights = layer.dequantize()
        result = layer(x)
    assert torch.equal(weights, oracle)
    torch.testing.assert_close(result, x @ oracle.T, rtol=0, atol=0)
    assert all(event.key != "aten::repeat_interleave" for event in prof.key_averages())
