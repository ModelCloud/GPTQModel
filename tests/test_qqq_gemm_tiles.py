# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

import pytest

from gptqmodel.nn_modules.qlinear.qqq_gemm_tiles import qqq_gemm_tile


@pytest.mark.parametrize("family", ["ada", "blackwell", "other"])
@pytest.mark.parametrize("group_size", [128, 0])
def test_cuda_tile_selection_preserves_launch_cutoff(family, group_size):
    assert qqq_gemm_tile(16, group_size, family) == (16, 64, 4, 2)
    assert qqq_gemm_tile(17, group_size, family) == (32, 64, 4, 2)


@pytest.mark.parametrize(
    ("group_size", "rows", "expected"),
    [
        (128, 32, (16, 64, 4, 2)),
        (128, 33, (32, 64, 2, 1)),
        (0, 8, (8, 128, 4, 1)),
        (0, 9, (32, 64, 2, 1)),
    ],
)
def test_rdna4_tile_selection_uses_representation_cutoff(group_size, rows, expected):
    assert qqq_gemm_tile(rows, group_size, "rdna4") == expected
