# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Independent FP64 oracle for NVFP4 block-scale candidate selection."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.quantization.activation_floatx import (
    _nvfp4_mse_quantize_block_chunk,
    nvfp4_block_qdq,
)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
RECIPES = ("nvidia", "four_six", "least_squares", "least_squares_grid")
_E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _e4m3_grid(device: torch.device) -> torch.Tensor:
    """Positive finite E4M3FN values indexed by hardware code 1..126."""
    codes = torch.arange(1, 127, dtype=torch.uint8)
    return codes.view(torch.float8_e4m3fn).to(torch.float64).to(device)


def _round_e2m1_fp64(x: torch.Tensor) -> torch.Tensor:
    """Round FP64 values to E2M1 with ties-to-even, independent of Torch."""
    levels = torch.tensor(_E2M1_LEVELS, dtype=torch.float64, device=x.device)
    distance = (x.abs().unsqueeze(-1) - levels).abs()
    minimum = distance.min(dim=-1, keepdim=True).values
    tied = distance == minimum
    even = torch.arange(levels.numel(), device=x.device) % 2 == 0
    even_tied = tied & even
    has_even = even_tied.any(dim=-1, keepdim=True)
    chosen = torch.where(has_even, even_tied, tied)
    index = chosen.to(torch.int64).argmax(dim=-1)
    sign = torch.where(torch.signbit(x), -torch.ones_like(x), torch.ones_like(x))
    return levels[index] * sign


def _round_e4m3_fp64(value: torch.Tensor, grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Round FP64 values onto the E4M3 grid; return values and codes 1..126."""
    distance = (value.unsqueeze(-1) - grid).abs()
    minimum = distance.min(dim=-1, keepdim=True).values
    tied = distance == minimum
    codes = torch.arange(1, 127, device=value.device)
    even_tied = tied & (codes % 2 == 0)
    has_even = even_tied.any(dim=-1, keepdim=True)
    chosen = torch.where(has_even, even_tied, tied)
    code = chosen.to(torch.int64).argmax(dim=-1) + 1
    return grid[code - 1], code


def _oracle_nvfp4_search(
    blocks: torch.Tensor, global_scale: torch.Tensor | float, recipe: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP64 implementation of the NVFP4 candidate search."""
    x = blocks.to(torch.float64)
    gs = float(global_scale.item()) if isinstance(global_scale, torch.Tensor) else float(global_scale)
    grid = _e4m3_grid(blocks.device)
    amax = x.abs().amax(dim=-1)
    unit_code = int((grid - 1.0).abs().argmin().item()) + 1
    best_error = torch.full_like(amax, torch.inf)
    best_code = torch.full_like(amax, unit_code, dtype=torch.int64)
    best_values = torch.zeros_like(x)
    seeds: list[tuple[torch.Tensor, torch.Tensor]] = []

    def evaluate(local: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale = local * gs
        values = _round_e2m1_fp64(x / scale.unsqueeze(-1))
        error = (values * scale.unsqueeze(-1) - x).square().sum(dim=-1)
        valid = torch.isfinite(scale) & (scale > 0)
        return values, torch.where(valid, error, torch.full_like(error, torch.inf))

    def refine(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        denominator = values.square().sum(dim=-1)
        optimal = (x * values).sum(dim=-1) / denominator.clamp_min(1.0)
        inverse = optimal / gs
        inverse = torch.where(
            denominator > 0,
            inverse.clamp(min=2.0**-9, max=448.0),
            torch.ones_like(inverse),
        )
        return _round_e4m3_fp64(inverse, grid)

    maxima = (6.0,) if recipe == "nvidia" else (4.0, 6.0)
    for maximum in maxima:
        inverse = amax / (maximum * gs)
        inverse = torch.where(
            amax > 0,
            inverse.clamp(min=2.0**-9, max=448.0),
            torch.ones_like(inverse),
        )
        local, code = _round_e4m3_fp64(inverse, grid)
        values, error = evaluate(local)
        seeds.append((local, values))
        use = error < best_error
        best_error = torch.where(use, error, best_error)
        best_code = torch.where(use, code, best_code)
        best_values = torch.where(use.unsqueeze(-1), values, best_values)

    if recipe not in {"nvidia", "four_six"}:
        for _local, values in seeds:
            local, code = refine(values)
            values, error = evaluate(local)
            use = error < best_error
            best_error = torch.where(use, error, best_error)
            best_code = torch.where(use, code, best_code)
            best_values = torch.where(use.unsqueeze(-1), values, best_values)

        best_local, code = refine(best_values)
        values, error = evaluate(best_local)
        use = error < best_error
        best_error = torch.where(use, error, best_error)
        best_code = torch.where(use, code, best_code)
        best_values = torch.where(use.unsqueeze(-1), values, best_values)

        if recipe == "least_squares_grid":
            center = best_code.clone()
            for offset in range(-8, 9):
                candidate_code = (center + offset).clamp(1, 126)
                local = grid[candidate_code - 1]
                values, error = evaluate(local)
                use = error < best_error
                best_error = torch.where(use, error, best_error)
                best_code = torch.where(use, candidate_code, best_code)
                best_values = torch.where(use.unsqueeze(-1), values, best_values)

    local = best_code.to(torch.uint8).view(torch.float8_e4m3fn).reshape(-1, 1)
    return local, best_values.to(torch.float32)


def _dyadic_blocks() -> torch.Tensor:
    torch.manual_seed(20261231)
    blocks = (torch.randint(-64, 65, (128, 16), dtype=torch.int64) / 8.0).to(torch.float32)
    blocks[0].zero_()
    blocks[1] = torch.tensor(
        [
            0.0,
            -0.0,
            0.25,
            0.5,
            0.75,
            1.0,
            1.25,
            1.5,
            1.75,
            2.0,
            2.5,
            3.0,
            3.5,
            4.0,
            5.0,
            6.0,
        ],
        dtype=torch.float32,
    )
    blocks[2] = -blocks[1]
    blocks[3, 0] = -0.0
    return blocks


def _bitwise_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    return torch.equal(
        actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("recipe", RECIPES)
@pytest.mark.parametrize("scale", [0.25, 1.0, 4.0])
def test_nvfp4_block_search_matches_fp64_oracle(recipe, scale, device):
    blocks = _dyadic_blocks().to(device)
    global_scale = torch.tensor(scale, dtype=torch.float32, device=device)

    actual_local, actual_values = _nvfp4_mse_quantize_block_chunk(blocks, global_scale, recipe)
    expected_local, expected_values = _oracle_nvfp4_search(blocks, global_scale, recipe)

    assert _bitwise_equal(actual_local, expected_local)
    assert _bitwise_equal(actual_values, expected_values)
    assert actual_values.dtype == torch.float32


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("recipe", RECIPES)
def test_nvfp4_block_qdq_matches_fp64_dequant(recipe, device):
    blocks = _dyadic_blocks().to(device)
    global_scale = torch.tensor(1.0, dtype=torch.float32, device=device)
    actual = nvfp4_block_qdq(blocks, global_scale, recipe)
    local, values = _oracle_nvfp4_search(blocks, global_scale, recipe)
    expected = (values.to(torch.float64) * local.to(torch.float64) * global_scale.to(torch.float64)).to(torch.float32)

    assert actual.dtype == blocks.dtype
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
