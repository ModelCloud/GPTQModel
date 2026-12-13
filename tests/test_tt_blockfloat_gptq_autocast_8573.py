# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

from gptqmodel.utils.tt_blockfloat_quant import gptq_solve_blockfloat


def _sequential_oracle(weight, hessian, axis):
    adjusted = hessian.double()
    adjusted = adjusted + torch.eye(adjusted.shape[0], dtype=adjusted.dtype) * (0.01 * adjusted.diag().mean())
    factor = torch.linalg.cholesky(torch.linalg.inv(adjusted)).T
    work = weight.double().clone()
    fixed_steps = torch.tensor([
        [2.0 ** (math.floor(math.log2(float(block.abs().max()))) - 2) for block in row.split(16)]
        for row in work
    ], dtype=torch.float64)
    quantized = torch.empty_like(work)
    for column in range(work.shape[1]):
        if axis == "in":
            step = fixed_steps[:, column // 16]
            quantized[:, column] = (work[:, column] / step).round().clamp(-7, 7) * step
        else:
            for start in range(0, work.shape[0], 16):
                lanes = work[start:start + 16, column]
                base = math.floor(math.log2(float(lanes.abs().max())))
                candidates = []
                for exponent in (base, base - 1, base + 1):
                    step = 2.0 ** (exponent - 2)
                    q = (lanes / step).round().clamp(-7, 7) * step
                    candidates.append(((q - lanes).square().sum().item(), q))
                quantized[start:start + 16, column] = min(candidates, key=lambda pair: pair[0])[1]
        error = (work[:, column] - quantized[:, column]) / factor[column, column]
        work[:, column:] -= error[:, None] * factor[column, column:]
    return quantized.float()


@pytest.mark.parametrize("axis", ["in", "out"])
def test_blockfloat_gptq_preserves_fp32_error_feedback_under_autocast(axis):
    generator = torch.Generator().manual_seed(9)
    weight = torch.randn(32, 144, generator=generator) * 0.1
    x = torch.randn(256, 144, generator=generator)
    hessian = x.T @ x
    expected = _sequential_oracle(weight, hessian, axis)
    ordinary = gptq_solve_blockfloat(weight, hessian, bits=4, block_axis=axis)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = gptq_solve_blockfloat(weight, hessian, bits=4, block_axis=axis)
        assert torch.is_autocast_enabled("cpu")
    torch.testing.assert_close(ordinary, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_in_axis_gptq_computes_fixed_block_scales_once():
    generator = torch.Generator().manual_seed(9)
    weight = torch.randn(32, 144, generator=generator) * 0.1
    x = torch.randn(256, 144, generator=generator)
    hessian = x.T @ x
    expected = _sequential_oracle(weight, hessian, "in")
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        actual = gptq_solve_blockfloat(weight, hessian, bits=4, block_axis="in")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert sum(event.count for event in profile.key_averages() if event.key == "aten::pow") <= 2
