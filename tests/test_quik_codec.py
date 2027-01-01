# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.quantization.quik_codec import (
    LAYOUT_ID,
    QUIK_ACTIVATION_BITS,
    QUIK_BITS,
    compute_row_scales,
    decode_quik_rows,
    decode_quik_weight,
    pack_codes,
    packed_bytes,
    packed_words,
    payload_bytes,
    quantize_codes,
    reconstruct_from_codes,
    stored_bpw,
    unpack_codes,
    validate_quik_tensors,
)


def _packed_word(codes, bits=4):
    return pack_codes(torch.tensor([codes], dtype=torch.int64), bits)[0, 0].item()


def test_constants_and_nibble_order():
    assert LAYOUT_ID == "quik-v1"
    assert QUIK_BITS == (4, 8)
    assert QUIK_ACTIVATION_BITS == (4, 16)
    # The paper's hand example: c = [-8, -1, 0, 7] packs to bytes F8 70.
    word = _packed_word([-8, -1, 0, 7], bits=4)
    assert (word & 0xFFFFFFFF) == 0x000070F8
    # Even columns use the low nibble and odd columns the high nibble.
    assert _packed_word([-8, 7], bits=4) & 0xFF == 0x78
    assert _packed_word([0, -1], bits=4) & 0xFF == 0xF0


@pytest.mark.parametrize("bits", [4, 8])
def test_pack_unpack_round_trip_odd_tail_and_padding(bits):
    h = 1 << (bits - 1)
    rows, cols = 3, 37
    generator = torch.Generator().manual_seed(41 + bits)
    codes = torch.randint(-h, h, (rows, cols), generator=generator, dtype=torch.int8)
    packed = pack_codes(codes, bits)
    assert packed.dtype == torch.int32
    assert packed.shape == (rows, packed_words(cols, bits))
    assert torch.equal(unpack_codes(packed, rows, cols, bits), codes)

    # Unused tail bits must be zero; a nonzero tail is rejected.
    bad = packed.clone()
    bad[0, -1] |= 1 << 31
    with pytest.raises(ValueError, match="padding"):
        unpack_codes(bad, rows, cols, bits)


@pytest.mark.parametrize("bits", [4, 8])
def test_pack_rejects_out_of_range_codes(bits):
    h = 1 << (bits - 1)
    with pytest.raises(ValueError, match="range"):
        pack_codes(torch.tensor([[h]], dtype=torch.int64), bits)
    with pytest.raises(ValueError, match="range"):
        pack_codes(torch.tensor([[-h - 1]], dtype=torch.int64), bits)


@pytest.mark.parametrize("bits", [4, 8])
def test_symmetric_grid_scale_zero_row_and_rne_clamp(bits):
    h = 1 << (bits - 1)
    zero_row = torch.zeros((1, 8), dtype=torch.float64)
    scales = compute_row_scales(zero_row, bits, torch.float32)
    assert torch.equal(scales, torch.full((1,), 1.0 / (h - 1), dtype=torch.float32))
    assert torch.equal(
        quantize_codes(zero_row, scales, bits),
        torch.zeros((1, 8), dtype=torch.int8),
    )

    # With unit scale, round-to-even ties resolve to even codes and the grid
    # clips to [-h, h-1].
    weights = torch.tensor([[0.5, 1.5, -0.5, 7.0, -9.0, 9.0]], dtype=torch.float64)
    unit = torch.ones((1,), dtype=torch.float64)
    weights_before = weights.clone()
    codes = quantize_codes(weights, unit, bits)
    expected = [0, 2, 0, 7, max(-h, -9), min(h - 1, 9)]
    assert codes[0].tolist() == expected
    assert torch.equal(weights, weights_before)
    assert torch.equal(
        reconstruct_from_codes(codes, unit),
        torch.tensor([[float(value) for value in expected]], dtype=torch.float64),
    )


def test_payload_bytes_match_paper_budget():
    # N=K=4096, F=256, B=4, FP16 scales and tail, FP32 row sums and two
    # int32 index tables: 10,018,816 bytes, 4.77734375 stored BPW.
    total = payload_bytes(
        4096,
        4096,
        bits=4,
        kept_columns=256,
        storage_bytes=2,
        activation_bits=16,
    )
    assert total == 10_018_816
    assert stored_bpw(
        4096,
        4096,
        bits=4,
        kept_columns=256,
        storage_bytes=2,
        activation_bits=16,
    ) == pytest.approx(4.77734375)
    assert packed_bytes(33, 4) == 20


def test_decode_rows_scatter_and_validation():
    in_features, out_features, bits, kept = 11, 3, 4, 2
    low_columns = in_features - kept
    perm = torch.tensor([4, 0, 9, 7, 1, 10, 2, 5, 8, 6, 3], dtype=torch.int32)
    inv_perm = torch.argsort(perm.to(torch.int64)).to(torch.int32)
    kept_indices = perm[low_columns:]

    h = 1 << (bits - 1)
    codes = torch.randint(-h, h, (out_features, low_columns), dtype=torch.int8)
    scales = torch.tensor([0.5, 1.0, 2.0], dtype=torch.float16)
    kept_weight = torch.tensor(
        [[0.1, 0.2], [-0.3, 0.4], [0.5, -0.6]], dtype=torch.float16
    )
    qweight = pack_codes(codes, bits)
    rows_sum = (
        (codes.to(torch.float32) * scales.to(torch.float32).unsqueeze(1))
        .sum(dim=1)
        .to(torch.float16)
    )
    validate_quik_tensors(
        qweight,
        scales,
        kept_weight,
        perm,
        inv_perm,
        rows_sum,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
        kept_columns=kept,
    )
    expected = torch.zeros((out_features, in_features), dtype=torch.float64)
    low_cols = perm[:low_columns].to(torch.long)
    expected[:, low_cols] = codes.to(torch.float64) * scales.to(torch.float64).unsqueeze(1)
    expected[:, kept_indices.to(torch.long)] = kept_weight.to(torch.float64)

    for start, stop in ((0, 3), (1, 2)):
        actual = decode_quik_rows(
            qweight,
            scales,
            kept_weight,
            perm,
            inv_perm,
            start=start,
            stop=stop,
            in_features=in_features,
            out_features=out_features,
            bits=bits,
            dtype=torch.float64,
        )
        assert torch.equal(actual, expected[start:stop])
    full = decode_quik_weight(
        qweight,
        scales,
        kept_weight,
        perm,
        inv_perm,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
        dtype=torch.float64,
    )
    assert torch.equal(full, expected)

    # Reject non-permutation, non-inverse, nonfinite scale and bad shapes.
    with pytest.raises(ValueError, match="permutation"):
        validate_quik_tensors(
            qweight,
            scales,
            kept_weight,
            torch.zeros_like(perm),
            inv_perm,
            rows_sum,
            in_features=in_features,
            out_features=out_features,
            bits=bits,
            kept_columns=kept,
        )
    bad_inv = inv_perm.clone()
    bad_inv[0] = (bad_inv[0] + 1) % in_features
    with pytest.raises(ValueError, match="inverse"):
        validate_quik_tensors(
            qweight,
            scales,
            kept_weight,
            perm,
            bad_inv,
            rows_sum,
            in_features=in_features,
            out_features=out_features,
            bits=bits,
            kept_columns=kept,
        )
    with pytest.raises(ValueError, match="finite|positive"):
        validate_quik_tensors(
            qweight,
            torch.tensor([0.0, 1.0, 1.0], dtype=torch.float16),
            kept_weight,
            perm,
            inv_perm,
            rows_sum,
            in_features=in_features,
            out_features=out_features,
            bits=bits,
            kept_columns=kept,
        )


@pytest.mark.parametrize("bits", [4, 8])
def test_payload_bytes_includes_packed_row_padding(bits):
    codes = torch.zeros((3, 9), dtype=torch.int8)
    packed = pack_codes(codes, bits)
    scales, sums = torch.ones(3), torch.zeros(3)
    kept = torch.zeros((3, 2))
    perm = torch.arange(11, dtype=torch.int32)
    expected = sum(t.nbytes for t in (packed, scales, sums, kept, perm, perm))
    assert payload_bytes(11, 3, bits, 2, 4) == expected


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("sum_dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_validate_rejects_inconsistent_rows_sum_across_tiles(bits, sum_dtype):
    rows, in_features, kept = 300, 11, 2
    low_columns = in_features - kept
    h = 1 << (bits - 1)
    generator = torch.Generator().manual_seed(11750 + bits)
    codes = torch.randint(
        -h, h, (rows, low_columns), generator=generator, dtype=torch.int8
    )
    qweight = pack_codes(codes, bits)
    scales = torch.full((rows,), 0.25, dtype=sum_dtype)
    kept_weight = torch.zeros((rows, kept), dtype=sum_dtype)
    perm = torch.arange(in_features, dtype=torch.int32)
    inv_perm = perm.clone()
    rows_sum = (
        codes.sum(dim=1, dtype=torch.int64).float() * scales.float()
    ).to(sum_dtype)

    kwargs = {
        "in_features": in_features,
        "out_features": rows,
        "bits": bits,
        "kept_columns": kept,
    }
    validate_quik_tensors(
        qweight, scales, kept_weight, perm, inv_perm, rows_sum, **kwargs
    )

    # Mutate the final row so validation must reach the last row tile.
    bad_rows_sum = rows_sum.clone()
    bad_rows_sum[-1] += 1
    with pytest.raises(ValueError, match="rows_sum"):
        validate_quik_tensors(
            qweight, scales, kept_weight, perm, inv_perm, bad_rows_sum, **kwargs
        )


@pytest.mark.parametrize("bits", [4, 8])
def test_validate_rows_sum_zero_low_columns_requires_zero(bits):
    in_features, out_features = 4, 3
    qweight = torch.empty((out_features, 0), dtype=torch.int32)
    scales = torch.ones((out_features,), dtype=torch.float32)
    kept_weight = torch.zeros((out_features, in_features), dtype=torch.float32)
    perm = torch.arange(in_features, dtype=torch.int32)
    inv_perm = perm.clone()
    rows_sum = torch.zeros((out_features,), dtype=torch.float32)
    kwargs = {
        "in_features": in_features,
        "out_features": out_features,
        "bits": bits,
        "kept_columns": in_features,
    }
    validate_quik_tensors(
        qweight, scales, kept_weight, perm, inv_perm, rows_sum, **kwargs
    )
    bad_rows_sum = rows_sum.clone()
    bad_rows_sum[1] = 1.0
    with pytest.raises(ValueError, match="rows_sum"):
        validate_quik_tensors(
            qweight, scales, kept_weight, perm, inv_perm, bad_rows_sum, **kwargs
        )
