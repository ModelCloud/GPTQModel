# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Scratch bounds for the TT int4 packing and dequant reference helpers."""

import pytest
import torch

from gptqmodel.utils import tt_int4_kernel as kern


def _profile(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profile:
        result = fn()
    events = profile.events()
    max_event = max((event.cpu_memory_usage or 0) for event in events)
    total_positive = sum(max(0, event.cpu_memory_usage or 0) for event in events)
    return result, max_event, total_positive


def _expected_pack(codes: torch.Tensor) -> torch.Tensor:
    groups = codes.reshape(-1, 8).to(torch.int64) & 0xF
    words = torch.zeros(groups.size(0), dtype=torch.int64, device=codes.device)
    for lane in range(8):
        words |= groups[:, lane] << (4 * lane)
    words &= 0xFFFFFFFF
    return words.to(torch.int32)


def _expected_reference(words: torch.Tensor, scale: float, zero: int) -> torch.Tensor:
    flat = words.reshape(-1).to(torch.int64) & 0xFFFFFFFF
    lanes = [((flat >> (4 * lane)) & 0xF).to(torch.float32) for lane in range(8)]
    codes = torch.stack(lanes, dim=1).reshape(-1)
    values = scale * (codes - float(zero))
    bits = values.to(torch.float32).view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    return (bits & 0xFFFF0000).to(torch.int32).view(torch.float32)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int32, torch.int64])
def test_pack_codes_to_words_bounds_int64_scratch(dtype):
    n = 1 << 20  # 1 MiB uint8 codes -> 512 KiB int32 words
    codes = (torch.arange(n, dtype=torch.int64) * 7 % 16).to(dtype)
    expected = _expected_pack(codes)

    actual, max_event, total = _profile(lambda: kern.pack_codes_to_words(codes))

    assert torch.equal(actual, expected)
    output_bytes = actual.numel() * actual.element_size()
    # The old path widened every code to int64 (8 bytes/code) and built the
    # words as int64; the bounded path never stages more than one byte/code.
    assert max_event <= n
    assert total < 24 * output_bytes


def test_pack_codes_to_words_rejects_non_multiple_of_eight():
    with pytest.raises(ValueError, match="multiple of 8"):
        kern.pack_codes_to_words(torch.zeros(7, dtype=torch.uint8))


def test_pack_codes_to_words_preserves_nibble_order_and_masks():
    codes = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int64)
    assert kern.pack_codes_to_words(codes).item() & 0xFFFFFFFF == 0x76543210
    # Values wider than a nibble must be masked to their low nibble.
    wide = torch.tensor([16, 33, 50, 67, 84, 101, 118, 135], dtype=torch.int64)
    assert kern.pack_codes_to_words(wide).item() == kern.pack_codes_to_words(wide & 0xF).item()


def test_pack_tile_words_matches_the_lane_oracle():
    nk = 3
    generator = torch.Generator().manual_seed(17)
    codes = torch.randint(0, 16, (nk * 1024,), dtype=torch.int64, generator=generator)
    order = kern.tile_order_indices()
    actual = kern._pack_tile_words(codes, nk, order)

    expected = torch.zeros(nk * 128, dtype=torch.int64)
    for k in range(nk):
        mem = codes[k * 1024 : (k + 1) * 1024][order]
        for lane in range(8):
            expected[k * 128 : (k + 1) * 128] |= (mem[lane::8] & 0xF) << (4 * lane)

    assert torch.equal(actual.to(torch.int64) & 0xFFFFFFFF, expected & 0xFFFFFFFF)


def test_reference_dequant_bounds_scratch_to_output():
    nwords = 1 << 16
    generator = torch.Generator().manual_seed(91)
    words = torch.randint(-(1 << 31), 1 << 31, (nwords,), dtype=torch.int32, generator=generator)
    expected = _expected_reference(words, 0.0173, 7)

    actual, max_event, total = _profile(lambda: kern.reference_dequant(words, 0.0173, 7))

    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    output_bytes = actual.numel() * actual.element_size()
    assert max_event < 2 * output_bytes
    assert total < 20 * output_bytes


def test_reference_dequant_matches_independent_bf16_truncation():
    words = torch.tensor([0x76543210, -1, 0x0FEDCBA9, 0x12345678], dtype=torch.int32)
    for scale, zero in ((0.0173, 7), (-1.5, 0), (0.0, -1), (1e-30, 3)):
        expected = _expected_reference(words, scale, zero)
        actual = kern.reference_dequant(words, scale, zero)
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_bf16_truncate_bounds_int64_scratch():
    n = 1 << 20  # 4 MiB float32 plane
    values = torch.randn(n, dtype=torch.float32, generator=torch.Generator().manual_seed(3))
    bits = values.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    expected = (bits & 0xFFFF0000).to(torch.int32).view(torch.float32)

    actual, max_event, total = _profile(lambda: kern.bf16_truncate(values))

    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    output_bytes = values.numel() * values.element_size()
    # The old path widened the whole plane to int64 twice (8 bytes/element).
    assert max_event <= output_bytes + (1 << 20)
    assert total < 4 * output_bytes
