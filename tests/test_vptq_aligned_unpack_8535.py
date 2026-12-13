# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""VPTQ index decode splits aligned words instead of gathering two per value (#8535)."""

import pytest
import torch

from gptqmodel.utils.vptq import unpack_vptq_indices


pytestmark = [pytest.mark.cpu]


def _window_oracle(packed: torch.Tensor, index_bits: int, num_elements: int, res_bits: int):
    """The previous implementation: a 64-bit window over two gathered words."""

    total_bits = index_bits + res_bits
    bit_offsets = torch.arange(num_elements, dtype=torch.int64) * total_bits
    word_offsets = bit_offsets // 32
    shifts = bit_offsets % 32
    lower = packed[..., word_offsets].to(torch.int64) & 0xFFFFFFFF
    upper = packed[..., (word_offsets + 1).clamp_max(packed.shape[-1] - 1)]
    merged = lower | ((upper.to(torch.int64) & 0xFFFFFFFF) << 32)
    merged = (merged >> shifts) & ((1 << total_bits) - 1)
    indices = merged & ((1 << index_bits) - 1)
    res_indices = (merged >> index_bits) & ((1 << res_bits) - 1) if res_bits else None
    return indices, res_indices


@pytest.mark.parametrize(
    ("index_bits", "res_bits", "num_elements"),
    [
        (12, 4, 1023),
        (12, 4, 9),
        (12, 4, 1),
        (8, 0, 100),
        (4, 0, 77),
        (32, 0, 2),
        (16, 0, 64),
        (7, 3, 100),
    ],
)
def test_aligned_and_generic_widths_match_the_window_oracle(index_bits, res_bits, num_elements):
    total_bits = index_bits + res_bits
    words = (num_elements * total_bits + 31) // 32 + 1
    generator = torch.Generator().manual_seed(index_bits * 100 + num_elements)
    packed = torch.randint(-2**31, 2**31, (3, words), generator=generator, dtype=torch.int32)

    expected_indices, expected_res = _window_oracle(packed, index_bits, num_elements, res_bits)
    indices, res_indices = unpack_vptq_indices(packed, index_bits, num_elements, res_bits=res_bits)

    assert torch.equal(indices, expected_indices)
    if res_bits:
        assert torch.equal(res_indices, expected_res)
    else:
        assert res_indices is None


def test_aligned_decode_does_not_gather_per_index():
    generator = torch.Generator().manual_seed(0)
    packed = torch.randint(-2**31, 2**31, (4, 64), generator=generator, dtype=torch.int32)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        unpack_vptq_indices(packed, 12, 100, res_bits=4)

    gathers = sum(
        entry.count
        for entry in profile.key_averages()
        if entry.key in ("aten::index", "aten::index_select")
    )
    assert gathers == 0
