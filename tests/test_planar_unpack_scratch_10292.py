# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for planar unpack scratch (#10292).

The unpacker used to widen every packed word and the whole result to int64,
allocating several full-size intermediates. The result is int32, so the decode
can run directly in int32 tiles with a bounded scratch buffer.
"""

from __future__ import annotations

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from gptqmodel.utils import planar_packing
from gptqmodel.utils.planar_packing import (
    PLANAR_FORMAT_BITS,
    planar_pack_rows,
    planar_unpack_cols,
    planar_unpack_rows,
)


# Independent layout description from the gptq_p format documentation.
_PLANES = {
    2: ((2, 0),),
    3: ((2, 0), (1, 2)),
    4: ((4, 0),),
    5: ((4, 0), (1, 4)),
    6: ((4, 0), (2, 4)),
    7: ((4, 0), (2, 4), (1, 6)),
    8: ((8, 0),),
}


def _reference_unpack_rows(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Decode packed int32 words with Python integers, independent of Torch ops."""
    rows, cols = packed.shape
    blocks = rows // bits
    words = packed.to(torch.int64).cpu().tolist()
    result = [[0] * cols for _ in range(blocks * 32)]

    for block in range(blocks):
        plane_row = 0
        for width, offset in _PLANES[bits]:
            pack_factor = 32 // width
            mask = (1 << width) - 1
            for plane_word in range(width):
                packed_row = words[block * bits + plane_row + plane_word]
                for col in range(cols):
                    word = packed_row[col] & 0xFFFFFFFF
                    for lane in range(pack_factor):
                        code = (word >> (lane * width)) & mask
                        out_row = block * 32 + plane_word * pack_factor + lane
                        result[out_row][col] |= code << offset
            plane_row += width

    return torch.tensor(result, dtype=torch.int32)


def _signed_words(rows: int, cols: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(10292)
    words = torch.randint(
        0,
        1 << 31,
        (rows, cols),
        dtype=torch.int64,
        generator=generator,
    ).to(torch.int32)
    words ^= torch.tensor(-(1 << 31), dtype=torch.int32)
    if rows:
        words[0, 0] = -(1 << 31)
        if cols > 1:
            words[0, 1] = -1
        if cols > 2:
            words[0, 2] = (1 << 31) - 1
    return words


@pytest.mark.parametrize("bits", PLANAR_FORMAT_BITS)
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
        ),
    ],
)
def test_planar_unpack_rows_signed_words_match_reference(bits: int, device: str):
    blocks = 3
    rows = blocks * bits
    cols = 7
    packed = _signed_words(rows, cols).to(device)

    actual = planar_unpack_rows(packed, bits)

    assert actual.dtype == torch.int32
    assert actual.device.type == device
    torch.testing.assert_close(actual.cpu(), _reference_unpack_rows(packed, bits))


@pytest.mark.parametrize("bits", PLANAR_FORMAT_BITS)
def test_planar_unpack_rows_multiple_tiles_match_reference(bits: int, monkeypatch):
    blocks = 5
    rows = blocks * bits
    cols = 7
    packed = _signed_words(rows, cols)
    bytes_per_block = 32 * cols * 4
    # Force two blocks per tile so the loop covers full and partial tiles.
    monkeypatch.setattr(planar_packing, "_UNPACK_TILE_BYTES", bytes_per_block * 2)

    actual = planar_unpack_rows(packed, bits)

    assert torch.equal(actual, _reference_unpack_rows(packed, bits))


@pytest.mark.parametrize("bits", PLANAR_FORMAT_BITS)
def test_planar_pack_unpack_signed_words_roundtrip(bits: int):
    torch.manual_seed(bits)
    maxq = (1 << bits) - 1
    codes = torch.randint(0, maxq + 1, (64, 5), dtype=torch.int32)
    codes[0, :] = 0
    codes[1, :] = maxq

    packed = planar_pack_rows(codes, bits)
    assert torch.equal(planar_unpack_rows(packed, bits), codes)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bits", (3, 5, 6, 7))
def test_planar_unpack_rows_bounds_cuda_scratch(bits: int):
    rows = 4096 * bits // 32
    cols = 4096
    packed = _signed_words(rows, cols).cuda()
    output_bytes = 4096 * cols * 4

    # Warm the allocator and record only the unpack call's live peak.
    planar_unpack_rows(packed, bits)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()

    result = planar_unpack_rows(packed, bits)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before

    # The returned int32 matrix is 64 MiB. Allow a bounded tile of extra
    # scratch; the old int64 implementation peaked above 500 MiB.
    scratch_budget = 16 * 2**20
    assert peak <= output_bytes + scratch_budget, (
        f"{bits}-bit unpack allocated {peak / 2**20:.1f} MiB for a "
        f"{output_bytes / 2**20:.1f} MiB result with a "
        f"{scratch_budget / 2**20:.0f} MiB scratch budget"
    )
    assert result.dtype == torch.int32
    assert result.shape == (4096, cols)
    for block in (0, result.shape[0] // 64, result.shape[0] // 32 - 1):
        expected = _reference_unpack_rows(
            packed[block * bits : (block + 1) * bits].cpu(),
            bits,
        )
        assert torch.equal(result[block * 32 : (block + 1) * 32].cpu(), expected)


def _reference_unpack_cols(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """Independent column-oriented decode using the Python row reference."""

    return _reference_unpack_rows(
        packed.transpose(0, 1).contiguous().cpu(), bits
    ).transpose(0, 1).contiguous()


@pytest.mark.parametrize("bits", PLANAR_FORMAT_BITS)
def test_planar_unpack_cols_matches_reference(bits: int):
    rows = 5
    blocks = 3
    packed = _signed_words(rows, blocks * bits)

    actual = planar_unpack_cols(packed, bits)

    assert actual.dtype == torch.int32
    assert actual.device.type == "cpu"
    expected = _reference_unpack_cols(packed, bits)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("bits", PLANAR_FORMAT_BITS)
def test_planar_unpack_cols_multiple_tiles_match_reference(bits: int, monkeypatch):
    rows = 5
    blocks = 7
    packed = _signed_words(rows, blocks * bits)
    # Force two row tiles so the loop covers full and partial tiles.
    monkeypatch.setattr(planar_packing, "_UNPACK_TILE_BYTES", 32 * blocks * 4 * 2)

    actual = planar_unpack_cols(packed, bits)

    assert torch.equal(actual, _reference_unpack_cols(packed, bits))


def _profile_peak(fn):
    live = 0
    peak = 0

    def walk(event):
        nonlocal live, peak
        for child in getattr(event, "cpu_children", ()):
            walk(child)
        live += getattr(event, "self_cpu_memory_usage", 0) or 0
        if live > peak:
            peak = live

    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        result = fn()
    for event in prof.events():
        if getattr(event, "cpu_parent", None) is None:
            walk(event)
    return peak, result


def test_planar_unpack_cols_bounds_cpu_scratch():
    """Column unpack decodes row tiles directly instead of full transposes."""

    bits = 7
    rows = 4096
    blocks = 128
    packed = _signed_words(rows, blocks * bits)
    output_bytes = rows * blocks * 32 * 4

    peak, result = _profile_peak(lambda: planar_unpack_cols(packed, bits))

    # The old transpose wrapper held the full transposed input, unpacked plane
    # and transposed result together (128 MiB peak); tiling holds the 64 MiB
    # result plus one bounded tile.
    assert peak <= 100 * 2**20, (
        f"planar_unpack_cols peaked {peak / 2**20:.1f} MiB for a "
        f"{output_bytes / 2**20:.1f} MiB result"
    )
    assert result.shape == (rows, blocks * 32)
    for row in (0, rows // 2, rows - 1):
        expected = _reference_unpack_cols(
            packed[row : row + 1], bits
        )
        assert torch.equal(result[row : row + 1], expected)
