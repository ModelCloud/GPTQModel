# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Word-oriented generic AWQ packing must match a scalar bit-stream oracle.

The packer used to walk 32 code columns over padded INT64 words. It now builds
each output word from the fields that overlap it (#8456); the byte stream is a
compatibility contract with every other AWQ reader, so it is pinned against a
scalar packer for every supported width, partial final word, and straddling
field.
"""

import pytest
import torch

from gptqmodel_torch.awq import _pack_contiguous, pack_awq


def scalar_pack(row, bits):
    mask = (1 << bits) - 1
    out = []
    acc = 0
    width = 0
    for value in row:
        acc |= (int(value) & mask) << width
        width += bits
        while width >= 32:
            out.append(acc & 0xFFFFFFFF)
            acc >>= 32
            width -= 32
    if width:
        out.append(acc & 0xFFFFFFFF)
    return [word - (1 << 32) if word >= (1 << 31) else word for word in out]


def oracle(values, bits):
    rows = values.reshape(-1, values.shape[-1]).tolist()
    return torch.tensor([scalar_pack(row, bits) for row in rows], dtype=torch.int32)


@pytest.mark.parametrize("bits", range(2, 9))
@pytest.mark.parametrize("columns", [1, 7, 31, 32, 33, 64, 100])
def test_contiguous_packing_matches_the_scalar_stream(bits, columns):
    generator = torch.Generator().manual_seed(8456 + bits * 100 + columns)
    values = torch.randint(
        0, 1 << bits, (3, 2, columns), generator=generator, dtype=torch.int32
    )

    packed = _pack_contiguous(values, bits)

    assert packed.dtype is torch.int32
    assert torch.equal(packed.reshape(-1, packed.shape[-1]), oracle(values, bits))


@pytest.mark.parametrize("bits", range(2, 9))
def test_packing_ignores_bits_above_the_width(bits):
    generator = torch.Generator().manual_seed(bits)
    values = torch.randint(
        -(1 << 31), (1 << 31) - 1, (4, 70), generator=generator, dtype=torch.int32
    )
    masked = values & ((1 << bits) - 1)

    assert torch.equal(_pack_contiguous(values, bits), _pack_contiguous(masked, bits))


@pytest.mark.parametrize("bits", [2, 3, 5, 6, 7, 8])
def test_non_contiguous_codes_pack_like_contiguous_codes(bits):
    generator = torch.Generator().manual_seed(bits)
    base = torch.randint(0, 1 << bits, (8, 64), generator=generator, dtype=torch.int32)
    strided = base[::2, ::3]

    assert torch.equal(_pack_contiguous(strided, bits), _pack_contiguous(strided.contiguous(), bits))


@pytest.mark.parametrize("bits", [3, 8])
def test_int64_codes_return_the_int32_stream(bits):
    generator = torch.Generator().manual_seed(bits)
    values = torch.randint(0, 1 << bits, (5, 48), generator=generator, dtype=torch.int64)

    packed = _pack_contiguous(values, bits)

    assert packed.dtype is torch.int32
    assert torch.equal(packed, _pack_contiguous(values.to(torch.int32), bits))


def test_pack_awq_uses_the_word_oriented_stream_above_int4():
    generator = torch.Generator().manual_seed(4)
    iweights = torch.randint(0, 1 << 3, (16, 96), generator=generator, dtype=torch.int32)
    izeros = torch.randint(0, 1 << 3, (16, 96), generator=generator, dtype=torch.int32)

    qweight, qzeros = pack_awq(iweights, izeros, 3)

    assert torch.equal(qweight, _pack_contiguous(iweights, 3))
    assert torch.equal(qzeros, _pack_contiguous(izeros, 3))


def test_int4_keeps_the_classic_layout():
    generator = torch.Generator().manual_seed(44)
    codes = torch.randint(0, 16, (4, 64), generator=generator, dtype=torch.int32)

    qweight, qzeros = pack_awq(codes, codes, 4)

    # The classic layout still packs eight codes per int32 word.
    assert qweight.shape == (4, 8)
    assert qzeros.shape == (4, 8)
