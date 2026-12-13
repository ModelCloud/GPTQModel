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
