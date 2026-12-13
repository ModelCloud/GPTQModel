# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 replay finalizes block scales without a dense expansion (#8554)."""

import pytest
import torch

from gptqmodel.quantization.nvfp4 import (
    NVFP4_BLOCK,
    dequantize_nvfp4,
    gptq_nvfp4_quantize,
)


def _spd_hessian(columns: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    samples = torch.randn(columns, 4 * columns, generator=generator)
    hessian = samples @ samples.T / samples.shape[1]
    hessian.diagonal().add_(0.05)
    return hessian


def _weight(rows: int, columns: int, seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rows, columns, generator=generator, dtype=torch.float32)


def test_finalized_weight_matches_the_packed_decode():
    weight = _weight(32, 4 * NVFP4_BLOCK)
    hessian = _spd_hessian(weight.shape[1])

    for selector in ("max", "schur_replay"):
        result = gptq_nvfp4_quantize(weight, hessian, selector=selector, iterations=1)
        decoded = dequantize_nvfp4(result.packed, result.scale_codes, result.global_scale)
        assert torch.equal(result.weight, decoded), selector


def test_finalization_does_not_expand_scales(monkeypatch: pytest.MonkeyPatch):
    def _reject(*_args, **_kwargs):
        raise AssertionError("block scales were expanded to a dense weight-sized tensor")

    monkeypatch.setattr(torch.Tensor, "repeat_interleave", _reject)

    weight = _weight(64, 8 * NVFP4_BLOCK)
    hessian = _spd_hessian(weight.shape[1])
    result = gptq_nvfp4_quantize(weight, hessian, selector="schur_replay", iterations=1)

    assert result.weight.shape == weight.shape
    assert result.weight.dtype == torch.float32


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("selector", ["max", "schur_replay"])
def test_finalization_reuses_the_owned_replay_storage(device, selector):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    rows, groups = 23, 4
    weight = _weight(rows, groups * NVFP4_BLOCK).to(device)
    source = weight.clone()
    hessian = _spd_hessian(weight.shape[1]).to(device)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
        result = gptq_nvfp4_quantize(weight, hessian, selector=selector, iterations=1)

    codes = torch.stack((result.packed & 15, result.packed >> 4), dim=-1).long()
    levels = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], device=device
    )
    scales = result.scale_codes.view(torch.float8_e4m3fn).float() * result.global_scale
    expected = (levels[codes].reshape(rows, groups, NVFP4_BLOCK) * scales.unsqueeze(-1)).reshape_as(weight)
    torch.testing.assert_close(result.weight, expected, rtol=0, atol=0)
    torch.testing.assert_close(weight, source, rtol=0, atol=0)
    assert result.weight.data_ptr() != weight.data_ptr()
    rescale = {
        event.key
        for event in profile.key_averages(group_by_input_shape=True)
        if event.key in ("aten::mul", "aten::mul_") and event.input_shapes[0] == [rows, groups, NVFP4_BLOCK]
    }
    assert rescale == {"aten::mul_"}
