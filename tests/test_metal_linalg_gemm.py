# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parity tests for the exact-FP32 Metal GEMM primitives."""

import numpy as np
import pytest
import torch

from gptqmodel_torch.linalg.gemm import fp32_gemm, inverse_diagonal_blocks
from gptqmodel_torch.linalg.tri_inv import inverse_lower
from tests.metal_linalg_helpers import mx, np_of, requires_metal, spd


@requires_metal
@pytest.mark.parametrize(("m", "k", "n"), [(64, 64, 64), (128, 256, 96), (256, 128, 384)])
def test_fp32_gemm_is_bit_identical_to_torch(m, k, n):
    torch.manual_seed(m * k + n)
    a = torch.randn(m, k)
    b = torch.randn(k, n)
    actual = np_of(fp32_gemm(mx.array(a.numpy()), mx.array(b.numpy())))
    np.testing.assert_array_equal(actual, (a @ b).numpy())


@requires_metal
@pytest.mark.parametrize("n", [64, 128, 256])
def test_inverse_lower_matches_float64(n):
    lower = torch.linalg.cholesky(spd(n)).float()
    actual = np_of(inverse_lower(mx.array(lower.numpy())))
    expected = torch.linalg.inv(lower).numpy()
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-6


@requires_metal
def test_inverse_diagonal_blocks_matches_float64():
    lower = torch.linalg.cholesky(spd(128)).float()
    blocks = np_of(inverse_diagonal_blocks(mx.array(lower.numpy())))
    expected = torch.linalg.inv(lower)
    width = blocks.shape[-1]
    for index in range(blocks.shape[0]):
        start = index * width
        assert np.linalg.norm(blocks[index] - expected[start:start + width, start:start + width].numpy()) < 1e-6
