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
