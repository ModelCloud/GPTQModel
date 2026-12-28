# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.utils.tt_blockfloat_quant import (
    _pack_codes,
    decompose_blockfloat,
    gptq_solve_blockfloat,
    recompose_blockfloat,
)
from gptqmodel.utils.tt_packing import _repack_zero_words, unpack_tt_byte_planes_4bit


@pytest.mark.parametrize("axis", ["in", "out"])
def test_solver_converts_and_copies_only_once(axis):
    generator = torch.Generator().manual_seed(945)
    weight = torch.randn((16, 160), dtype=torch.bfloat16, generator=generator)
    x = torch.randn((320, 160), generator=generator)
    hessian = x.T @ x
    assert hessian[0, 1] != 0
    weight_before = weight.clone()
    hessian_before = hessian.clone()

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profile:
        result = gptq_solve_blockfloat(weight, hessian, bits=4, block_axis=axis)

    reference = gptq_solve_blockfloat(
        weight_before.float(), hessian_before.double() if axis == "out" else hessian_before,
        bits=4, block_axis=axis,
    )
    assert torch.equal(result, reference)
    assert torch.equal(weight, weight_before)
    assert torch.equal(hessian, hessian_before)
    sizes = {weight.numel() * 4}
    if axis == "out":
        sizes.add(hessian.numel() * 8)
    assert not any(e.name == "aten::clone" and e.cpu_memory_usage in sizes for e in profile.events())


@pytest.mark.parametrize("count", [64, 65])
def test_bf4_cpu_nibble_pack_preserves_bytes_without_widening(count):
    codes = (torch.arange(count) * 7 % 15).to(torch.uint8)
    source = codes.tolist()
    if count % 2:
        source.append(0)
    expected = torch.tensor([lo + 16 * hi for lo, hi in zip(source[::2], source[1::2])], dtype=torch.uint8)

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profile:
        actual = _pack_codes(codes, 4)

    assert torch.equal(actual, expected)
    assert torch.equal(_pack_codes(codes.int(), 4), expected)
    assert not any(
        e.name == "aten::_to_copy" and e.cpu_memory_usage == 2 * len(source[::2])
        for e in profile.events()
    )


def test_recompose_blockfloat_does_not_materialise_extra_weight_temporaries():
    rows, cols = 128, 256
    codes = (torch.arange(rows * cols) % 16).reshape(rows, cols).to(torch.uint8)
    exponents = torch.zeros((rows, cols // 16), dtype=torch.int8)
    weight_bytes = rows * cols * 4

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profile:
        actual = recompose_blockfloat(codes, exponents, bits=4)

    expected = (
        (codes.reshape(rows, cols // 16, 16).float() - 7) / 4 * torch.ones(rows, cols // 16, 1)
    ).reshape(rows, cols)
    assert torch.equal(actual, expected)
    assert not any(
        e.name in ("aten::sub", "aten::div", "aten::mul")
        and (e.cpu_memory_usage or 0) >= weight_bytes
        for e in profile.events()
    )
    total_positive = sum(max(0, e.cpu_memory_usage or 0) for e in profile.events())
    assert total_positive < 4 * weight_bytes


def test_decompose_blockfloat_folds_the_offset_without_a_full_float_copy():
    rows, cols = 32, 128
    codes = (torch.arange(rows * cols) % 15).reshape(rows, cols).to(torch.uint8)
    exponents = torch.randint(-4, 5, (rows, cols // 16), dtype=torch.int8)
    grid = (
        (codes.reshape(rows, cols // 16, 16).float() - 7) / 4
        * torch.pow(2.0, exponents.float()).unsqueeze(-1)
    ).reshape(rows, cols)
    weight_bytes = rows * cols * 4

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profile:
        actual_codes, actual_exponents = decompose_blockfloat(grid, bits=4)

    assert torch.equal(actual_codes, codes)
    assert torch.equal(actual_exponents, exponents)
    assert not any(
        e.name == "aten::add" and (e.cpu_memory_usage or 0) >= weight_bytes
        for e in profile.events()
    )


def test_repack_zero_words_v1_uses_word_width_scratch():
    groups, words = 64, 64
    qzeros = torch.randint(
        -(1 << 31), 1 << 31, (groups, words), dtype=torch.int32, generator=torch.Generator().manual_seed(7)
    )
    packed_bytes = qzeros.numel() * qzeros.element_size()

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
    ) as profile:
        zero_words, neg_one = _repack_zero_words(
            qzeros, groups=groups, out_features=words * 8, qzero_format=1
        )

    assert zero_words.dtype is torch.uint32
    assert neg_one.shape == (groups, words * 8)
    assert not neg_one.any()
    shifts = torch.arange(0, 32, 4, dtype=torch.int64).view(1, 1, -1)
    stored = (qzeros.to(torch.int64).unsqueeze(-1) >> shifts) & 0xF
    expected = ((stored + 1) & 0xF).reshape(groups, -1)
    actual = unpack_tt_byte_planes_4bit(
        zero_words.view(torch.uint8).reshape(groups, words, 4)
    )
    assert torch.equal(actual[:, : words * 8], expected)
    max_event = max((e.cpu_memory_usage or 0) for e in profile.events())
    # The old int64 [groups, words, 8] broadcast was 16x the packed word size.
    assert max_event <= 3 * packed_bytes
