# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent bit, byte, and decode oracles for the SliM-LLM layout."""

from __future__ import annotations

import math

import pytest
import torch

from gptqmodel.quantization import slim_llm_codec as codec


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _oracle_pack(values, bits):
    width = math.ceil(len(values) * bits / 8)
    data = bytearray(width)
    for index, value in enumerate(values):
        for bit in range(bits):
            if (value >> bit) & 1:
                position = index * bits + bit
                data[position // 8] |= 1 << (position % 8)
    return list(data)


def test_pack_unpack_matches_independent_bit_oracle():
    for bits in (1, 2, 3, 4, 5):
        values = [i % (1 << bits) for i in range(1, 25)]
        codes = torch.tensor([values], dtype=torch.int64)
        packed = codec.pack_codes(codes, bits)
        assert packed.dtype == torch.uint8
        assert packed.tolist() == [_oracle_pack(values, bits)]
        restored = codec.unpack_codes(packed, columns=len(values), bits=bits)
        assert restored.tolist() == [values]


@pytest.mark.parametrize("device", DEVICES)
def test_grouped_pack_roundtrip_and_row_offsets(device):
    lengths = [5, 3, 7]
    widths = [1, 2, 4]
    groups = [
        torch.randint(0, 1 << width, (4, length), generator=torch.Generator().manual_seed(11 + i)).to(device)
        for i, (length, width) in enumerate(zip(lengths, widths))
    ]
    packed = codec.pack_grouped_codes(groups, widths)
    assert packed.dtype == torch.uint8
    assert packed.numel() == 4 * sum(
        math.ceil(length * width / 8) for length, width in zip(lengths, widths)
    )
    restored = codec.unpack_grouped_codes(packed, 4, lengths, widths)
    for actual, expected in zip(restored, groups):
        assert torch.equal(actual, expected)


def test_decode_variable_width_rows_matches_scalar_oracle():
    out_features, in_features, group_size = 3, 10, 4
    lengths = codec.slim_llm_group_lengths(in_features, group_size)
    widths = torch.tensor([2, 1, 4], dtype=torch.uint8)
    raw_groups = [
        torch.tensor([[0, 1, 2, 3], [3, 0, 1, 2], [1, 1, 2, 2]], dtype=torch.int64),
        torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]], dtype=torch.int64),
        torch.tensor([[0, 15], [15, 0], [7, 8]], dtype=torch.int64),
    ]
    packed = codec.pack_grouped_codes(raw_groups, widths.tolist())
    scales = torch.tensor(
        [[0.5, 0.25, 0.125], [1.0, 0.5, 0.25], [0.25, 0.5, 1.0]],
        dtype=torch.float16,
    )
    zeros = torch.tensor(
        [[0.0, 0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 0.5, 0.0]],
        dtype=torch.float16,
    )
    decoded = codec.decode_slim_llm_weight(
        packed,
        widths,
        scales,
        zeros,
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
        dtype=torch.float64,
    )
    expected = torch.empty((out_features, in_features), dtype=torch.float64)
    starts = [0, 4, 8]
    for row in range(out_features):
        for group_index, (start, length, width) in enumerate(zip(starts, lengths, widths.tolist())):
            scale = float(scales[row, group_index])
            zero = float(zeros[row, group_index])
            codes = raw_groups[group_index][row]
            for offset in range(length):
                q = int(codes[offset])
                if width == 1:
                    value = zero + (2 * q - 1) * scale
                else:
                    value = scale * (q - zero)
                expected[row, start + offset] = value
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)


def test_payload_bytes_and_stored_bpw():
    out_features, in_features, group_size = 7, 10, 4
    lengths = codec.slim_llm_group_lengths(in_features, group_size)
    bits = torch.tensor([2, 1, 4], dtype=torch.uint8)
    payload = codec.slim_llm_payload_bytes(out_features, in_features, group_size, bits)
    code_bytes = out_features * sum(math.ceil(length * int(width) / 8) for length, width in zip(lengths, bits))
    metadata = out_features * len(lengths) * 2 * 2 + len(lengths)
    assert payload == code_bytes + metadata
    assert codec.slim_llm_stored_bpw(out_features, in_features, group_size, bits) == pytest.approx(
        8 * payload / (out_features * in_features)
    )


def test_validate_rejects_bad_padding_and_nonpositive_grid():
    lengths = [4, 4]
    widths = torch.tensor([2, 3], dtype=torch.uint8)
    groups = [torch.zeros((2, 4), dtype=torch.int64), torch.ones((2, 4), dtype=torch.int64)]
    packed = codec.pack_grouped_codes(groups, widths.tolist())
    scales = torch.ones((2, 2), dtype=torch.float16)
    zeros = torch.zeros((2, 2), dtype=torch.float16)
    codec.validate_slim_llm_tensors(
        packed, widths, scales, zeros, out_features=2, in_features=8, group_size=4
    )

    bad_scales = scales.clone()
    bad_scales[0, 1] = 0
    with pytest.raises(ValueError, match="scale"):
        codec.validate_slim_llm_tensors(
            packed, widths, bad_scales, zeros, out_features=2, in_features=8, group_size=4
        )

    bad_codes = packed.clone()
    # Second group has 3-bit codes over four columns: 12 bits -> padding bits 4..7.
    row_bytes = sum(math.ceil(length * int(width) / 8) for length, width in zip(lengths, widths))
    bad_codes[row_bytes - 1] |= 0xF0
    with pytest.raises(ValueError, match="padding"):
        codec.validate_slim_llm_tensors(
            bad_codes, widths, scales, zeros, out_features=2, in_features=8, group_size=4
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable")
@pytest.mark.parametrize("device", ["cuda"])
def test_decode_matches_cpu_on_accelerator(device):
    out_features, in_features, group_size = 5, 9, 4
    lengths = codec.slim_llm_group_lengths(in_features, group_size)
    widths = torch.tensor([3, 2, 4], dtype=torch.uint8)
    groups = [torch.randint(0, 1 << int(w), (out_features, length), generator=torch.Generator().manual_seed(23 + i)) for i, (length, w) in enumerate(zip(lengths, widths))]
    packed = codec.pack_grouped_codes(groups, widths.tolist())
    scales = torch.ones((out_features, 3), dtype=torch.float16)
    zeros = torch.zeros((out_features, 3), dtype=torch.float16)
    cpu = codec.decode_slim_llm_weight(packed, widths, scales, zeros, out_features=out_features, in_features=in_features, group_size=group_size)
    gpu = codec.decode_slim_llm_weight(packed.to(device), widths.to(device), scales.to(device), zeros.to(device), out_features=out_features, in_features=in_features, group_size=group_size)
    torch.testing.assert_close(gpu.cpu(), cpu, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype,bits", [(torch.int8, 7), (torch.int8, 8), (torch.uint8, 8)])
def test_pack_codes_full_integer_range(device, dtype, bits):
    values = [0, 1, torch.iinfo(dtype).max]
    codes = torch.tensor([values], dtype=dtype, device=device)
    packed = codec.pack_codes(codes, bits)
    assert packed.tolist() == [_oracle_pack(values, bits)]
    assert codec.unpack_codes(packed, len(values), bits).tolist() == [values]
    with pytest.raises(ValueError, match="codes must be in"):
        codec.pack_codes(codes, 6)
