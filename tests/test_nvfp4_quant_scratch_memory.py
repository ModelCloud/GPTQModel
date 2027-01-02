# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bound the transient planes of the NVFP4 GPTQ solver.

The solver used to materialize a second full FP32 projection plane for the
rounded units, a full-width INT64 ``searchsorted`` plane while deriving E2M1
codes, full-plane distance temporaries for E4M3 scale codes, and a full-width
rank-1 feedback product for every column.  These tests pin:

* a CUDA peak-allocation bound that the unbounded solver exceeds;
* bitwise equality between the tiled scratch path and the single-tile path on
  every boundary (scale tiles, code tiles, feedback tiles, scale-code tiles);
* unchanged handling of a non-contiguous transposed weight view.
"""

from __future__ import annotations

import pytest
import torch

import gptqmodel.quantization.nvfp4 as nvfp4_module
from gptqmodel.quantization.nvfp4 import (
    NVFP4_BLOCK,
    gptq_nvfp4_quantize,
)


_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
_MIB = 1024 * 1024


def _spd_hessian(columns: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    samples = torch.randn(columns, 2 * columns, generator=generator)
    hessian = samples @ samples.T / samples.shape[1]
    hessian.diagonal().add_(0.05)
    return hessian


def _peak_cuda_bytes(fn) -> int:
    output = fn()
    del output
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    output = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del output
    torch.cuda.empty_cache()
    return peak


@_CUDA
@pytest.mark.parametrize("selector", ("max", "schur_replay"))
def test_gptq_quantize_peak_allocation_is_bounded(selector):
    rows, columns = 4096, 2048
    generator = torch.Generator(device="cuda").manual_seed(17)
    weight = torch.randn(
        rows, columns, generator=generator, device="cuda"
    ) * 0.02
    hessian = _spd_hessian(columns, seed=23).to("cuda")

    peak = _peak_cuda_bytes(
        lambda: gptq_nvfp4_quantize(weight, hessian, selector=selector)
    )
    weight_bytes = weight.numel() * weight.element_size()
    # The pre-tiling solver materialized ~182 MiB above the inputs for this
    # shape: a second FP32 projection plane, a full INT64 code plane and a
    # full-width feedback product.  The bounded path peaks near 84-109 MiB
    # (2.6-3.4x the 32 MiB source weight), under the 4x gate.
    assert peak < 4 * weight_bytes, (
        f"NVFP4 GPTQ peak {peak / _MIB:.1f} MiB exceeds 4x the "
        f"{weight_bytes / _MIB:.1f} MiB source weight"
    )


@pytest.mark.parametrize("selector", ("max", "schur_replay"))
def test_gptq_tiled_scratch_matches_single_tile(monkeypatch, selector):
    rows, columns = 37, 64
    generator = torch.Generator().manual_seed(31)
    weight = torch.randn(rows, columns, generator=generator) * 0.2
    hessian = _spd_hessian(columns, seed=31)
    kwargs = {"selector": selector, "half_window": 2, "iterations": 2}

    expected = gptq_nvfp4_quantize(weight, hessian, **kwargs)

    # Force one-row/one-column tiles on every bounded pass.
    monkeypatch.setattr(nvfp4_module, "_SCALE_TILE_ELEMENTS", 16, raising=False)
    monkeypatch.setattr(nvfp4_module, "_CODE_TILE_ELEMENTS", 1, raising=False)
    monkeypatch.setattr(nvfp4_module, "_SCALE_CODE_TILE_ELEMENTS", 1, raising=False)
    monkeypatch.setattr(nvfp4_module, "_FEEDBACK_TILE_ELEMENTS", 3, raising=False)
    actual = gptq_nvfp4_quantize(weight, hessian, **kwargs)

    assert torch.equal(actual.weight, expected.weight)
    assert torch.equal(actual.packed, expected.packed)
    assert torch.equal(actual.scale_codes, expected.scale_codes)
    assert torch.equal(actual.global_scale, expected.global_scale)
    assert actual.stats == expected.stats
    assert torch.equal(weight, weight.clone())


@pytest.mark.parametrize("selector", ("max", "schur_replay"))
def test_gptq_noncontiguous_weight_matches_contiguous_control(selector):
    rows, columns = 24, 32
    generator = torch.Generator().manual_seed(41)
    source = torch.randn(columns, rows, generator=generator) * 0.2
    # A Conv1D layer hands over ``weight.t()``, a non-contiguous view.
    weight = source.t()
    assert not weight.is_contiguous()
    hessian = _spd_hessian(columns, seed=41)
    kwargs = {"selector": selector, "half_window": 1, "iterations": 1}

    actual = gptq_nvfp4_quantize(weight, hessian, **kwargs)
    expected = gptq_nvfp4_quantize(weight.contiguous(), hessian, **kwargs)

    assert torch.equal(actual.weight, expected.weight)
    assert torch.equal(actual.packed, expected.packed)
    assert torch.equal(actual.scale_codes, expected.scale_codes)
    assert torch.equal(actual.global_scale, expected.global_scale)
    assert torch.equal(source, weight.t())
    assert actual.weight.shape == weight.shape
    assert actual.weight.shape[-1] % NVFP4_BLOCK == 0


@_CUDA
def test_e2m1_pack_tile_scratch_and_special_values():
    # One full tile and a tail row. Include both signs of zero and NaN.
    values = torch.tensor(
        [0., -0., 0.25, -0.75, 1.25, -1.75, 2.5, -3.5,
         5., -6., float("inf"), -float("inf"), float("nan"), -float("nan"), 1., -1.],
        device="cuda",
    ).repeat(257, 256)
    pack = nvfp4_module._pack_e2m1_codes_tiled
    # FP32 magnitudes and INT32 bins plus packed output and allocator slack.
    assert _peak_cuda_bytes(lambda: pack(values)) <= 10 * _MIB
    expected = torch.tensor(
        [0x80, 0xA0, 0xC2, 0xE4, 0xF6, 0xF7, 0x80, 0xA2], dtype=torch.uint8, device="cuda"
    ).repeat(257, 256)
    assert torch.equal(pack(values), expected)


@_CUDA
def test_scale_code_tile_scratch_and_grid_boundaries():
    grid = torch.tensor([1., 2., 4., 8.], device="cuda")
    scales = torch.tensor([0., 1., 1.5, 2., 3., 5., 6., 9.], device="cuda").repeat(257, 128)
    encode = nvfp4_module._scale_codes_on_grid_tiled
    # A full 256K tile and a tail. Two INT64 endpoints, two FP32 distances,
    # comparison mask, packed result and some allocator headroom.
    assert _peak_cuda_bytes(lambda: encode(scales, grid)) <= 8 * _MIB
    expected = torch.tensor([1, 1, 1, 2, 2, 3, 3, 4], dtype=torch.uint8, device="cuda")
    assert torch.equal(encode(scales, grid), expected.repeat(257, 128))
