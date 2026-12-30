# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.quantization.owq_codec import (
    decode_owq_rows,
    decode_owq_weight,
    pack_codes,
    pack_zeros,
    packed_bytes,
    packed_words,
    payload_bytes,
    quantize_codes,
    reconstruct_from_codes,
    stored_bpw,
    unpack_codes,
    unpack_zeros,
    validate_owq_tensors,
)


def test_three_bit_vector_and_tail_padding():
    codes = torch.zeros((1, 32), dtype=torch.uint8)
    codes[0, 10] = 7
    codes[0, 21] = 7
    packed = pack_codes(codes, 3)
    assert packed.dtype == torch.int32
    assert [value & 0xFFFFFFFF for value in packed[0].tolist()] == [
        0xC0000000,
        0x80000001,
        0x00000003,
    ]
    assert torch.equal(unpack_codes(packed, 1, 32, 3), codes)

    partial = torch.zeros((1, 33), dtype=torch.uint8)
    partial[0, 32] = 5
    packed_partial = pack_codes(partial, 3)
    assert packed_words(33, 3) == 6
    assert packed_partial.shape == (1, 6)
    assert torch.equal(unpack_codes(packed_partial, 1, 33, 3), partial)

    bad = packed_partial.clone()
    bad[0, -1] |= 1 << 30
    with pytest.raises(ValueError, match="padding"):
        unpack_codes(bad, 1, 33, 3)


def test_four_bit_round_trip_and_bounds():
    torch.manual_seed(0)
    codes = torch.randint(0, 16, (4, 40), dtype=torch.int64)
    packed = pack_codes(codes, 4)
    assert packed.shape == (4, 8)
    assert torch.equal(unpack_codes(packed, 4, 40, 4), codes.to(torch.uint8))
    with pytest.raises(ValueError, match="out of range"):
        pack_codes(torch.full((1, 4), 16, dtype=torch.int64), 4)


def test_zero_nibbles_and_validation():
    zeros = torch.tensor([2, 5], dtype=torch.int64)
    packed = pack_zeros(zeros, 4)
    assert packed.tolist() == [0x52]
    assert torch.equal(unpack_zeros(packed, 2, 4), zeros)

    odd = torch.tensor([1, 2, 3], dtype=torch.int64)
    packed_odd = pack_zeros(odd, 4)
    assert torch.equal(unpack_zeros(packed_odd, 3, 4), odd)
    bad_tail = packed_odd.clone()
    bad_tail[-1] |= 0x10
    with pytest.raises(ValueError, match="tail nibble"):
        unpack_zeros(bad_tail, 3, 4)
    with pytest.raises(ValueError, match="out of range"):
        pack_zeros(torch.tensor([8], dtype=torch.int64), 3)


@pytest.mark.parametrize(
    ("packed_zeros", "scale", "error"),
    [(0x08, 1.0, "zero point"), (0x10, 1.0, "tail nibble"), (0, 0.0, "positive"), (0, float("nan"), "finite")],
)
def test_row_decode_checks_zero_points_and_scales_by_default(packed_zeros, scale, error):
    codes = torch.tensor([[3]], dtype=torch.uint8)
    qweight = pack_codes(codes, 3)
    row = {"start": 0, "stop": 1, "in_features": 1, "out_features": 1, "bits": 3}
    valid = decode_owq_rows(qweight, torch.ones(1), torch.zeros(1, dtype=torch.uint8), **row)
    assert valid.item() == 3.0
    with pytest.raises(ValueError, match=error):
        decode_owq_rows(
            qweight,
            torch.tensor([scale]),
            torch.tensor([packed_zeros], dtype=torch.uint8),
            **row,
        )


def test_quantize_round_to_even_and_reconstruct():
    weights = torch.tensor([[0.5, 1.5, -0.5, 7.0]], dtype=torch.float64)
    scales = torch.tensor([1.0], dtype=torch.float32)
    zeros = torch.tensor([0], dtype=torch.int64)
    codes = quantize_codes(weights, scales, zeros, 3)
    # Torch round is round-to-even: 0.5 -> 0, 1.5 -> 2, -0.5 -> 0, 7 -> clamp 7.
    assert codes.tolist() == [[0, 2, 0, 7]]
    decoded = reconstruct_from_codes(codes, scales, zeros, 3)
    assert decoded.dtype == torch.float64
    assert torch.equal(decoded, torch.tensor([[0.0, 2.0, 0.0, 7.0]], dtype=torch.float64))


def test_payload_and_bpw_account_for_every_field():
    no_bias = payload_bytes(4096, 4096, 3, 4, 2)
    with_bias = payload_bytes(4096, 4096, 3, 4, 2, bias_bytes=8192)
    assert no_bias == 6_334_480
    assert with_bias == 6_342_672
    assert stored_bpw(4096, 4096, 3, 4, 2, bias_bytes=8192) == pytest.approx(
        8 * with_bias / (4096 * 4096)
    )
    assert packed_bytes(4096, 3) == 1536


def test_decode_tiles_and_weak_override():
    out_features, in_features, bits = 4, 35, 3
    codes = torch.randint(0, 8, (out_features, in_features), dtype=torch.uint8)
    scales = torch.tensor([0.25, 0.5, 1.0, 2.0], dtype=torch.float16)
    zeros = torch.tensor([2, 4, 1, 0], dtype=torch.int64)
    weak_indices = torch.tensor([1, 17], dtype=torch.int32)
    codes[:, weak_indices.long()] = zeros.to(torch.uint8).unsqueeze(1)
    weak_weight = torch.tensor(
        [[0.125, -0.25], [1.5, 2.25], [3.5, -4.5], [0.0, 0.75]],
        dtype=torch.float16,
    )
    qweight = pack_codes(codes, bits)
    packed_zeros = pack_zeros(zeros, bits)
    validate_owq_tensors(
        qweight,
        scales,
        packed_zeros,
        weak_indices,
        weak_weight,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
    )
    full = decode_owq_weight(
        qweight,
        scales,
        packed_zeros,
        weak_indices,
        weak_weight,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
    )
    rows = decode_owq_rows(
        qweight,
        scales,
        packed_zeros,
        start=1,
        stop=3,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
        dtype=torch.float64,
    )
    expected = reconstruct_from_codes(
        codes[1:3], scales[1:3], zeros[1:3], bits, dtype=torch.float64
    )
    assert torch.equal(rows, expected)
    assert torch.equal(full[:, weak_indices.long()], weak_weight.float())

    bad_slots = codes.clone()
    bad_slots[0, 1] = (bad_slots[0, 1] + 1) % 8
    with pytest.raises(ValueError, match="zero point"):
        validate_owq_tensors(
            pack_codes(bad_slots, bits),
            scales,
            packed_zeros,
            weak_indices,
            weak_weight,
            in_features=in_features,
            out_features=out_features,
            bits=bits,
        )
