# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Block-float exponent recovery broadcasts scales instead of expanding them (#8556)."""

from unittest.mock import patch

import torch

from gptqmodel.utils.tt_blockfloat_quant import (
    BLOCKFLOAT_BLOCK,
    decompose_blockfloat,
    quantize_blockfloat,
    recompose_blockfloat,
)


def _grid_weight(rows: int, groups: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(7)
    weight = torch.randn(rows, groups * BLOCKFLOAT_BLOCK, generator=generator)
    # Push some blocks into different binades so the exponent search has to
    # consider candidates on both sides of the base exponent (#5648).
    weight[0, :BLOCKFLOAT_BLOCK] *= 1e-6
    weight[1, :BLOCKFLOAT_BLOCK] *= 1e6
    return quantize_blockfloat(weight, 4)[0]


def test_decompose_round_trips_on_mixed_exponents():
    grid = _grid_weight(64, 8)

    codes, exponents = decompose_blockfloat(grid, bits=4)

    assert torch.equal(recompose_blockfloat(codes, exponents, bits=4), grid)


def test_decompose_does_not_expand_block_scales():
    grid = _grid_weight(32, 4)

    def _reject(*_args, **_kwargs):
        raise AssertionError("block scales were expanded to a dense matrix")

    with patch.object(torch.Tensor, "repeat_interleave", _reject):
        codes, exponents = decompose_blockfloat(grid, bits=4)

    assert torch.equal(recompose_blockfloat(codes, exponents, bits=4), grid)


def test_decompose_reuses_codes_verified_with_the_first_exponent():
    codes = torch.tensor([-7, -3, -1, 0, 1, 3, 5, 6] * 2).repeat(32, 2)
    exponents = torch.arange(-32, 32, dtype=torch.int8).reshape(32, 2)
    grid = torch.ldexp(codes.reshape(32, 2, 16).float(), exponents.int().unsqueeze(-1) - 2)
    grid = grid.reshape(32, 32)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profile:
        actual, recovered = decompose_blockfloat(grid, bits=4)

    assert torch.equal(actual, (codes + 7).byte())
    assert torch.equal(recovered, exponents)
    assert torch.equal(recompose_blockfloat(actual, recovered, bits=4), grid)
    rounds = [e for e in profile.events() if e.name == "aten::round" and e.cpu_memory_usage == grid.numel() * 4]
    assert len(rounds) == 1
