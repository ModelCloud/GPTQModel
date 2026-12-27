# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.quantization.nvfp4 import gptq_nvfp4_quantize


def _decode_packed(result, device, divisor):
    levels = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=device,
        dtype=torch.float64,
    )
    indices = torch.stack((result.packed & 15, result.packed >> 4), dim=-1).long()
    values = levels[indices].reshape(4, 2, 16)
    scales = result.scale_codes.view(torch.float8_e4m3fn).double() * (result.global_scale.double() / divisor)
    return (values * scales.unsqueeze(-1)).reshape(4, 32)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("selector", ("max", "schur_replay"))
def test_gptq_feedback_preserves_finite_high_range(device, selector):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    axis = torch.zeros(32, device=device)
    axis[0], axis[16] = 45, 1.6
    hessian = torch.outer(axis, axis) + 0.15 * torch.eye(32, device=device)
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn((4, 32), generator=generator).clamp(-2, 2).to(device) * 0.8
    divisor = 2.0**127
    high_weight = weight * divisor
    original = high_weight.clone()

    ordinary = gptq_nvfp4_quantize(weight, hessian, selector=selector)
    high = gptq_nvfp4_quantize(high_weight, hessian, selector=selector)

    assert torch.isfinite(high_weight).all()
    assert torch.equal(high_weight, original)
    assert torch.equal(high.scale_codes, ordinary.scale_codes)
    assert torch.equal(high.global_scale / divisor, ordinary.global_scale)
    samples = torch.cat((axis.double().unsqueeze(0), 0.15**0.5 * torch.eye(32, device=device, dtype=torch.float64)))
    source = samples @ weight.double().mT
    expected = _decode_packed(ordinary, device, 1.0)
    actual = _decode_packed(high, device, divisor)

    def projection_error(replay):
        return float((samples @ replay.mT - source).square().sum() / source.square().sum())

    assert projection_error(actual) == projection_error(expected)
    assert torch.equal(high.packed, ordinary.packed)
    assert torch.equal(high.weight / divisor, ordinary.weight)
    torch.testing.assert_close(high.weight / divisor, actual.float(), rtol=1.2e-7, atol=0)
    if selector == "schur_replay":
        assert high.stats.changed_groups == ordinary.stats.changed_groups
        assert high.stats.old_score / divisor**2 == ordinary.stats.old_score
        assert high.stats.new_score / divisor**2 == ordinary.stats.new_score
