# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GAR's within-group order must not depend on the device or a tie's luck.

``compute_local_perms`` used CUDA ``topk`` for the typical group sizes while
the CPU path used ``torch.sort``. ``topk`` does not define the order of equal
keys, so a diagonal with ties (dead columns, equally important channels)
produced a different group-aware permutation on CPU and CUDA even though both
paths describe "descending importance". The local sort is stable now and the
two devices agree.
"""

import pytest
import torch

from gptqmodel.quantization.gar import (
    compose_final_perm,
    compute_global_perm,
    compute_local_perms,
    extend_perm_with_tail,
    invert_perm,
)


def _tie_diagonal(columns=64, group_size=16):
    diagonal = torch.zeros(columns)
    diagonal[::4] = 1.0
    diagonal[1::4] = 1.0
    return diagonal, group_size


def test_equal_diagonal_entries_keep_their_column_order_on_cpu():
    group_size = 16
    diagonal = torch.ones(64)

    local = compute_local_perms(diagonal, group_size)

    assert torch.equal(local[0], torch.arange(group_size))


def test_equal_diagonal_entries_match_on_cpu_and_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the cross-device check")
    diagonal, group_size = _tie_diagonal()

    cpu = compute_local_perms(diagonal, group_size)
    cuda = compute_local_perms(diagonal.cuda(), group_size).cpu()

    assert torch.equal(cpu, cuda)
    cpu_final = compose_final_perm(
        cpu, compute_global_perm(diagonal, group_size), group_size
    )
    cuda_final = compose_final_perm(
        cuda, compute_global_perm(diagonal.cuda(), group_size), group_size
    )
    assert torch.equal(cpu_final, cuda_final)


@pytest.mark.parametrize("columns,group_size", [(64, 16), (80, 16), (96, 32)])
def test_random_diagonals_match_on_cpu_and_cuda(columns, group_size):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the cross-device check")
    generator = torch.Generator().manual_seed(7101 + columns + group_size)
    diagonal = torch.rand(columns, generator=generator)

    cpu = compute_local_perms(diagonal, group_size)
    cuda = compute_local_perms(diagonal.cuda(), group_size).cpu()

    assert torch.equal(cpu, cuda)


def test_the_final_permutation_is_valid_and_keeps_group_membership():
    diagonal, group_size = _tie_diagonal(columns=80, group_size=16)

    local = compute_local_perms(diagonal, group_size)
    final = extend_perm_with_tail(
        compose_final_perm(local, compute_global_perm(diagonal, group_size), group_size),
        diagonal.numel(),
    )

    assert sorted(final.tolist()) == list(range(diagonal.numel()))
    for new_group in range(diagonal.numel() // group_size):
        old_group = final[new_group * group_size:(new_group + 1) * group_size] // group_size
        assert int(old_group.min()) == int(old_group.max())


def test_the_uncovered_tail_keeps_its_columns():
    perm = torch.arange(0, 64)
    extended = extend_perm_with_tail(perm, 70)

    assert extended.tolist() == list(range(70))


@pytest.mark.parametrize("groupsize", [0, -1, -8])
def test_non_positive_groupsize_raises_value_error(groupsize):
    diagonal = torch.ones(16)
    with pytest.raises(ValueError, match="groupsize must be positive"):
        compute_local_perms(diagonal, groupsize)
    with pytest.raises(ValueError, match="groupsize must be positive"):
        compute_global_perm(diagonal, groupsize)
    with pytest.raises(ValueError, match="groupsize must be positive"):
        compose_final_perm([], torch.empty(0, dtype=torch.long), groupsize)


def test_compose_final_perm_handles_empty_list():
    empty_global = torch.empty(0, dtype=torch.long)
    result = compose_final_perm([], empty_global, 16)
    assert result.shape == (0,)
    assert result.dtype == torch.long


@pytest.mark.parametrize("dtype", [torch.int16, torch.int32, torch.int64])
def test_invert_perm_preserves_integer_dtypes(dtype):
    perm = torch.tensor([3, 0, 4, 1, 2], dtype=dtype)
    inv = invert_perm(perm)
    assert inv.dtype == dtype
    assert torch.equal(inv[perm.to(torch.long)], torch.arange(perm.numel(), dtype=dtype))
