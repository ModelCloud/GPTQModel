# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.utils.tt_blockfloat_quant import _pack_codes, gptq_solve_blockfloat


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
