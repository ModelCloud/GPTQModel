# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for planar packing scratch.

The packer used to widen every input code and every output word to int64, then
allocate a second full int32 result.  These tests pin the packed bytes to an
independent NumPy layout reference and bound the CUDA transient scratch while
the packer runs in int32 tiles.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gptqmodel.utils import planar_packing
from gptqmodel.utils.planar_packing import (
    PLANAR_FORMAT_BITS,
    planar_pack_cols,
    planar_pack_rows,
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


def _reference_pack_rows(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack ``[rows, cols]`` codes along dim 0 with NumPy uint32 bit fields."""
    values = codes.detach().cpu().numpy().astype(np.int64)
    rows, cols = values.shape
    blocks = rows // 32
    words = np.zeros((blocks * bits, cols), dtype=np.uint32)

    for block in range(blocks):
        plane_row = 0
        for width, offset in _PLANES[bits]:
            pack_factor = 32 // width
            mask = (1 << width) - 1
            for plane_word in range(width):
                first = block * 32 + plane_word * pack_factor
                word = np.zeros(cols, dtype=np.uint32)
                for lane in range(pack_factor):
                    code = (values[first + lane] >> offset) & mask
                    word |= np.left_shift(code.astype(np.uint32), np.uint32(lane * width))
                words[block * bits + plane_row + plane_word] = word
            plane_row += width
    return torch.from_numpy(words.view(np.int32)).clone()


def _reference_pack_cols(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack ``[rows, cols]`` codes along dim 1 with NumPy uint32 bit fields."""
    values = codes.detach().cpu().numpy().astype(np.int64)
    rows, cols = values.shape
    blocks = cols // 32
    words = np.zeros((rows, blocks * bits), dtype=np.uint32)

    for block in range(blocks):
        plane_row = 0
        for width, offset in _PLANES[bits]:
            pack_factor = 32 // width
            mask = (1 << width) - 1
            for plane_word in range(width):
                first = block * 32 + plane_word * pack_factor
                word = np.zeros(rows, dtype=np.uint32)
                for lane in range(pack_factor):
                    code = (values[:, first + lane] >> offset) & mask
                    word |= np.left_shift(code.astype(np.uint32), np.uint32(lane * width))
                words[:, block * bits + plane_row + plane_word] = word
            plane_row += width
    return torch.from_numpy(words.view(np.int32)).clone()


def _codes(rows: int, cols: int, bits: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(20261230 + bits)
    maxq = (1 << bits) - 1
    codes = torch.randint(0, maxq + 1, (rows, cols), generator=generator, dtype=torch.int32)
    if rows:
        codes[0, :] = 0
    if rows > 1:
        codes[1, :] = maxq
    return codes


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
@pytest.mark.parametrize("orientation", ["rows", "cols"])
def test_planar_pack_matches_reference(bits: int, device: str, orientation: str):
    codes = _codes(96, 64, bits).to(device)
    if orientation == "rows":
        actual = planar_pack_rows(codes, bits)
        expected = _reference_pack_rows(codes, bits)
    else:
        actual = planar_pack_cols(codes, bits)
        expected = _reference_pack_cols(codes, bits)

    assert actual.dtype == torch.int32
    assert actual.device.type == device
    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize("bits", PLANAR_FORMAT_BITS)
@pytest.mark.parametrize("orientation", ["rows", "cols"])
def test_planar_pack_multiple_tiles_match_reference(bits: int, orientation: str, monkeypatch):
    codes = _codes(192, 192, bits)
    if orientation == "rows":
        bytes_per_block = 32 * codes.shape[1] * 4
        monkeypatch.setattr(planar_packing, "_PACK_TILE_BYTES", bytes_per_block * 2, raising=False)
        actual = planar_pack_rows(codes, bits)
        expected = _reference_pack_rows(codes, bits)
    else:
        bytes_per_row = codes.shape[1] * 4
        monkeypatch.setattr(planar_packing, "_PACK_TILE_BYTES", bytes_per_row * 37, raising=False)
        actual = planar_pack_cols(codes, bits)
        expected = _reference_pack_cols(codes, bits)

    assert torch.equal(actual, expected)


def test_planar_pack_wide_codes_keep_the_same_low_bits():
    """Casting a tile to int32 must preserve the low bits of wider inputs."""
    generator = torch.Generator().manual_seed(20261230)
    bits = 7
    maxq = (1 << bits) - 1
    codes = torch.randint(-(1 << 40), 1 << 40, (64, 64), generator=generator, dtype=torch.int64)
    codes[0, :] = 0
    codes[1, :] = maxq
    codes[2, :] = -1
    codes[3, :] = (1 << 32) + maxq

    assert torch.equal(planar_pack_rows(codes, bits), _reference_pack_rows(codes, bits))
    assert torch.equal(planar_pack_cols(codes, bits), _reference_pack_cols(codes, bits))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("orientation", ["rows", "cols"])
@pytest.mark.parametrize("bits", (3, 5, 7))
def test_planar_pack_bounds_cuda_scratch(bits: int, orientation: str):
    rows = 4096
    cols = 4096
    generator = torch.Generator(device="cuda").manual_seed(20261230 + bits)
    codes = torch.randint(0, 1 << bits, (rows, cols), generator=generator, dtype=torch.int32, device="cuda")
    output_bytes = rows * cols * bits // 8

    pack = planar_pack_rows if orientation == "rows" else planar_pack_cols
    # Warm the allocator and record only this call's live peak.
    pack(codes, bits)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()

    packed = pack(codes, bits)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before

    # The returned int32 plane is unavoidable.  Allow a 32 MiB tile budget;
    # the old int64 path peaked above 500 MiB for this shape.
    scratch_budget = 32 * 2**20
    assert peak <= output_bytes + scratch_budget, (
        f"{bits}-bit planar {orientation} pack allocated {peak / 2**20:.1f} MiB "
        f"for a {output_bytes / 2**20:.1f} MiB result with a "
        f"{scratch_budget / 2**20:.0f} MiB scratch budget"
    )

    if orientation == "rows":
        expected_first = _reference_pack_rows(codes[:32].cpu(), bits)
        expected_last = _reference_pack_rows(codes[-32:].cpu(), bits)
        assert torch.equal(packed[:bits].cpu(), expected_first)
        assert torch.equal(packed[-bits:].cpu(), expected_last)
    else:
        expected_first = _reference_pack_cols(codes[:, :32].cpu(), bits)
        expected_last = _reference_pack_cols(codes[:, -32:].cpu(), bits)
        assert torch.equal(packed[:, :bits].cpu(), expected_first)
        assert torch.equal(packed[:, -bits:].cpu(), expected_last)
