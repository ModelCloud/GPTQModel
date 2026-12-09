# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""The activation-order permutation must not need a second full-size weight.

``W = W[:, perm]`` allocated a copy the size of the FP32 working weight, and
both copies stayed live until the block pass -- so the duplicate was still
resident when the Hessian inverse ran, which is the peak for a wide-input
projection such as ``down_proj``.  The gather is now chunked through a bounded
scratch and written back in place, and it has to stay bit-identical.
"""

import pytest
import torch

from gptqmodel.quantization import gptq as gptq_mod
from gptqmodel.quantization.gptq import _apply_column_permutation, _permutation_scratch


@pytest.mark.parametrize(
    ("rows", "columns"),
    [
        (4096, 4096),
        (11008, 4096),
        (4096, 11008),
        (1, 5),
        (5, 1),
        (7, 3),
        (0, 4),
    ],
)
def test_chunked_permutation_matches_the_full_gather(rows, columns):
    torch.manual_seed(rows * 31 + columns)
    weight = torch.randn(rows, columns)
    perm = torch.randperm(columns)
    expected = weight[:, perm].clone()

    scratch, chunk = _permutation_scratch(weight)
    _apply_column_permutation(weight, perm, scratch, chunk)

    assert torch.equal(weight, expected)


def test_chunked_permutation_is_a_no_op_for_the_identity():
    torch.manual_seed(0)
    weight = torch.randn(64, 48)
    expected = weight.clone()

    scratch, chunk = _permutation_scratch(weight)
    _apply_column_permutation(weight, torch.arange(48), scratch, chunk)

    assert torch.equal(weight, expected)


@pytest.mark.parametrize(
    ("rows", "columns"),
    [(11008, 4096), (4096, 11008), (3, 1 << 20)],
)
def test_permutation_scratch_stays_within_the_budget(rows, columns):
    weight = torch.empty(rows, columns)
    scratch, chunk = _permutation_scratch(weight)

    assert scratch.numel() <= gptq_mod._PERMUTE_CHUNK_VALUES
    assert scratch.shape == (chunk, columns)
    assert 1 <= chunk <= rows
