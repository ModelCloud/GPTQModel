# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AAAC codec tests against independent byte and arithmetic oracles."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.quantization import aaac_codec as codec


def _bytes_to_float16(pair):
    bits = int(pair[0]) | (int(pair[1]) << 8)
    # The stored magnitude is the sign-cleared FP16 value.
    bits &= 0x7FFF
    return torch.tensor([bits], dtype=torch.uint16).view(torch.float16).item()


def _byte_to_float8(value):
    return torch.tensor([int(value)], dtype=torch.uint8).view(torch.float8_e4m3fn).float().item()


def test_aaac_layout_constants_and_geometry():
    assert codec.AAAC_LAYOUT_VERSION == "aaac-v1"
    assert codec.AAAC_BITS == 4
    assert codec.AAAC_TABLE_SIZE == 16
    assert codec.AAAC_NUM_TABLES == 2
    assert codec.AAAC_GROUP_SIZES == (16, 128)
    assert codec.scale_type_for_group_size(16) == "e4m3fn"
    assert codec.scale_type_for_group_size(128) == "fp16"
    assert codec.scale_bytes_for_group_size(16) == 1
    assert codec.scale_bytes_for_group_size(128) == 2

    assert codec.padded_in_features(129, 16) == 144
    assert codec.padded_in_features(129, 128) == 256
    assert codec.scale_group_count(129, 16) == 9
    assert codec.scale_group_count(129, 128) == 2
    assert codec.selection_group_count(129, 16, 16) == 9
    assert codec.selection_group_count(129, 128, 16) == 16

    for bad in (0, 32, 64, 256):
        with pytest.raises(ValueError):
            codec.scale_type_for_group_size(bad)
    for selection, group in ((0, 128), (24, 128), (128, 16), (True, 128)):
        with pytest.raises(ValueError):
            codec.validate_selection_group_size(selection, group)


def test_aaac_payload_budget_matches_spec():
    # P/2 index bytes, d * P/g scale bytes, 64 bytes for the two tables,
    # plus ceil(P / (8 S)) selection bytes only when S < g.
    assert codec.payload_bytes(4096, 4096, 16, 16) == 9_437_248
    assert codec.payload_bytes(4096, 4096, 128, 128) == 8_650_816
    assert codec.payload_bytes(4096, 4096, 128, 16) == 8_781_888

    assert codec.estimate_bpw(4096, 4096, 16, 16) == pytest.approx(4.5000305, abs=1e-7)
    assert codec.estimate_bpw(4096, 4096, 128, 128) == pytest.approx(4.1250305, abs=1e-7)
    assert codec.estimate_bpw(4096, 4096, 128, 16) == pytest.approx(4.1875305, abs=1e-7)


def test_aaac_indices_low_nibble_first_and_roundtrip():
    packed = codec.pack_indices(torch.tensor([[1, 15, 0, 2]], dtype=torch.int64))
    assert packed.dtype == torch.uint8
    assert packed.tolist() == [[0xF1, 0x20]]
    unpacked = codec.unpack_indices(packed, out_features=1, padded_in_features=4)
    assert unpacked.tolist() == [[1, 15, 0, 2]]

    torch.manual_seed(3)
    for width in (2, 4, 16, 34, 128):
        codes = torch.randint(0, 16, (5, width), dtype=torch.int64)
        packed = codec.pack_indices(codes)
        assert codec.unpack_indices(packed, out_features=5, padded_in_features=width).tolist() == codes.tolist()

    with pytest.raises(ValueError):
        codec.pack_indices(torch.tensor([[0, 16]], dtype=torch.int64))
    with pytest.raises(ValueError):
        codec.pack_indices(torch.tensor([[0, 1, 2]], dtype=torch.int64))


def test_aaac_scale_bytes_and_rounding_boundaries():
    # 10.5 / 7 = 1.5 -> FP16 0x3E00, stored little-endian as 00 BE.
    weight = torch.zeros((1, 128), dtype=torch.float64)
    weight[0, 0] = 10.5
    raw, values = codec.encode_scales(
        weight, group_size=128, selection_group_size=128, selection=torch.tensor([[1]])
    )
    assert raw.dtype == torch.uint8 and tuple(raw.shape) == (1, 1, 2)
    assert raw[0, 0].tolist() == [0x00, 0xBE]
    assert values[0, 0].item() == pytest.approx(1.5)

    # g=16 uses E4M3FN: absmax 6 -> 1.0 -> byte 0x38.
    weight16 = torch.zeros((1, 16), dtype=torch.float64)
    weight16[0, 0] = 6.0
    raw16, values16 = codec.encode_scales(weight16, group_size=16, selection_group_size=16)
    assert raw16[0, 0].tolist() == [0x38]
    assert values16[0, 0].item() == pytest.approx(1.0)
    assert _byte_to_float8(0x38) == pytest.approx(1.0)
    assert _bytes_to_float16([0x00, 0xBE]) == pytest.approx(1.5)

    # All-zero group uses scale 1.0, not zero.
    zero = torch.zeros((1, 128), dtype=torch.float64)
    raw_zero, values_zero = codec.encode_scales(zero, 128, 128)
    assert raw_zero[0, 0].tolist() == [0x00, 0x3C]
    assert values_zero[0, 0].item() == 1.0

    # Positive FP16 subnormal roundtrip.
    sub = torch.zeros((1, 128), dtype=torch.float64)
    sub[0, 0] = 7.0 * 6e-8
    raw_sub, values_sub = codec.encode_scales(sub, 128, 128)
    stored = _bytes_to_float16(raw_sub[0, 0].tolist())
    assert stored > 0.0
    assert values_sub[0, 0].item() == pytest.approx(stored)

    # Nonzero group rounding to zero or overflowing is rejected.
    under = torch.zeros((1, 128), dtype=torch.float64)
    under[0, 0] = 7.0 * 1e-8
    with pytest.raises(ValueError):
        codec.encode_scales(under, 128, 128)
    over = torch.zeros((1, 128), dtype=torch.float64)
    over[0, 0] = 7.0 * 70000.0
    with pytest.raises(ValueError):
        codec.encode_scales(over, 128, 128)
    over8 = torch.zeros((1, 16), dtype=torch.float64)
    over8[0, 0] = 6.0 * 500.0
    with pytest.raises(ValueError):
        codec.encode_scales(over8, 16, 16)
    under8 = torch.zeros((1, 16), dtype=torch.float64, device="cpu")
    under8[0, 0] = 6.0 * 1e-4
    with pytest.raises(ValueError):
        codec.encode_scales(under8, 16, 16)


def test_aaac_selection_bitmap_and_sign_bits():
    selection = torch.tensor([[1, 0, 1]], dtype=torch.bool)
    packed = codec.pack_selection(selection)
    assert packed.dtype == torch.uint8
    assert packed.tolist() == [0x05]
    assert codec.unpack_selection(packed, out_features=1, selection_groups=3).tolist() == [[True, False, True]]

    long = torch.tensor([[1, 0, 1, 0, 1, 0, 1, 0, 1]], dtype=torch.bool)
    packed_long = codec.pack_selection(long)
    assert packed_long.tolist() == [0x55, 0x01]
    assert codec.unpack_selection(packed_long, out_features=1, selection_groups=9).tolist() == long.tolist()

    with pytest.raises(ValueError):
        codec.unpack_selection(torch.tensor([0x85], dtype=torch.uint8), out_features=1, selection_groups=3)


def test_aaac_tables_bf16_round_to_nearest_even_and_bytes():
    tables = torch.tensor(
        [[1.00390625, 1.01171875, -0.0, 0.0, 1.0] + [0.0] * 11,
         [0.5, 1.5, 2.5, 3.5, 4.5] + [0.0] * 11],
        dtype=torch.float64,
    )
    encoded = codec.encode_tables(tables)
    assert encoded.dtype == torch.bfloat16
    assert tuple(encoded.shape) == (2, 16)
    bits = encoded.view(torch.uint16).tolist()
    # 1 + 2^-8 ties to even 1.0; 1 + 3*2^-8 ties to even 1 + 2^-7.
    assert bits[0][0] == 0x3F80
    assert bits[0][1] == 0x3F82
    # 1.0 BF16 little-endian bytes are 80 3F.
    raw = encoded.view(torch.uint8)
    assert raw[0, 8:10].tolist() == [0x80, 0x3F]
    decoded = codec.decode_tables(encoded)
    assert decoded.dtype == torch.float32
    assert decoded[0, 0].item() == 1.0
    assert decoded[0, 1].item() == pytest.approx(1.015625)

    with pytest.raises((ValueError, FloatingPointError)):
        codec.encode_tables(torch.tensor([[float("nan")] + [0.0] * 15, [0.0] * 16]))


def test_aaac_decode_matches_hand_fixture_and_roundtrip():
    # 1x128 group, codes [1, 15, 0, 2] followed by zero tail codes.
    codes = torch.zeros((1, 128), dtype=torch.int64)
    codes[0, :4] = torch.tensor([1, 15, 0, 2])
    indices = codec.pack_indices(codes)
    tables = torch.zeros((2, 16), dtype=torch.float32)
    tables[1] = torch.arange(16, dtype=torch.float32)
    tables_bf16 = codec.encode_tables(tables)
    scales = torch.tensor([[[0x00, 0xBE]]], dtype=torch.uint8)  # FP16 1.5 with sign=1
    decoded = codec.decode_weight(
        indices, scales, tables_bf16, None,
        out_features=1, in_features=128, group_size=128, selection_group_size=128,
    )
    assert decoded.shape == (1, 128)
    assert decoded[0, :4].tolist() == pytest.approx([1.5, 22.5, 0.0, 3.0])
    assert torch.all(decoded[0, 4:] == 0)

    # Independent bitmap selection for S=16 under g=128.
    codes2 = torch.zeros((1, 128), dtype=torch.int64)
    codes2[0, :16] = 1
    idx2 = codec.pack_indices(codes2)
    tables2 = torch.stack(
        [torch.zeros(16, dtype=torch.float32), torch.ones(16, dtype=torch.float32)]
    )
    tables2_bf16 = codec.encode_tables(tables2)
    scale2 = torch.zeros((1, 1, 2), dtype=torch.uint8)
    scale2[0, 0] = torch.tensor([0x00, 0x3C])  # 1.0 FP16 positive
    selection_bits = torch.zeros((1, 8), dtype=torch.bool)
    selection_bits[0, 0] = True
    selection_bytes = codec.pack_selection(selection_bits)
    decoded2 = codec.decode_weight(
        idx2, scale2, tables2_bf16, selection_bytes,
        out_features=1, in_features=128, group_size=128, selection_group_size=16,
    )
    assert torch.all(decoded2[0, :16] == 1.0)
    assert torch.all(decoded2[0, 16:] == 0.0)


def test_aaac_selection_tile_crosses_byte_boundaries():
    # Three bits per row. Rows 1 and 2 span byte 0 and byte 1.
    bitmap = torch.tensor([0b11100101, 0b00001010], dtype=torch.uint8)
    expected = torch.tensor([[False, False, True], [True, True, False]])
    torch.testing.assert_close(codec.unpack_selection(bitmap, 4, 3, row_start=1, row_end=3), expected)


def test_aaac_pack_validation_checks_selected_decode_range():
    indices = torch.zeros((1, 8), dtype=torch.uint8)
    scales = torch.tensor([[[0x40]]], dtype=torch.uint8)  # Scale 2.
    tables = torch.zeros((2, 16), dtype=torch.bfloat16)
    tables[0, 1] = torch.finfo(torch.bfloat16).max
    geometry = {"out_features": 1, "in_features": 16, "group_size": 16, "selection_group_size": 16}

    # A finite but unused entry can exceed the decoder's range.
    codec.validate_aaac_tensors(indices, scales, tables, None, **geometry)
    indices[0, 0] = 1
    with pytest.raises(ValueError, match="decoded weights must be finite"):
        codec.validate_aaac_tensors(indices, scales, tables, None, **geometry)


def test_aaac_validate_rejects_malformed_payload():
    indices = torch.zeros((1, 8), dtype=torch.uint8)
    scales = torch.tensor([[[0x38]]], dtype=torch.uint8)
    tables = codec.encode_tables(torch.zeros((2, 16), dtype=torch.float32))
    codec.validate_aaac_tensors(
        indices, scales, tables, None,
        out_features=1, in_features=16, group_size=16, selection_group_size=16,
    )
    # Selection bitmap with nonzero padding bits: 16 columns, S=4 => 4 groups,
    # packed into one byte whose high four bits are padding.
    bitmap = torch.tensor([0x80], dtype=torch.uint8)
    with pytest.raises((ValueError, TypeError)):
        codec.validate_aaac_tensors(
            torch.zeros((1, 8), dtype=torch.uint8),
            torch.tensor([[[0x00, 0x3C]]], dtype=torch.uint8),
            tables, bitmap,
            out_features=1, in_features=16, group_size=16, selection_group_size=4,
        )
    # Nonzero tail nibble: in_features=4 pads to 16, so bytes 2..7 are tail.
    bad_indices = torch.tensor([[0, 0, 0x10, 0, 0, 0, 0, 0]], dtype=torch.uint8)
    with pytest.raises((ValueError, TypeError)):
        codec.validate_aaac_tensors(
            bad_indices, torch.tensor([[[0x38]]], dtype=torch.uint8), tables, None,
            out_features=1, in_features=4, group_size=16, selection_group_size=16,
        )
    # S<g scales must be positive and tables finite.
    negative_scale = torch.tensor([[[0x00, 0xBE]]], dtype=torch.uint16).to(torch.uint8)
    with pytest.raises((ValueError, TypeError)):
        codec.validate_aaac_tensors(
            torch.zeros((1, 64), dtype=torch.uint8),
            negative_scale,
            tables, torch.zeros((8,), dtype=torch.uint8),
            out_features=1, in_features=128, group_size=128, selection_group_size=16,
        )
    bad_tables = torch.full((2, 16), float("nan"), dtype=torch.bfloat16)
    with pytest.raises((ValueError, TypeError)):
        codec.validate_aaac_tensors(
            torch.zeros((1, 8), dtype=torch.uint8),
            torch.tensor([[[0x38]]], dtype=torch.uint8),
            bad_tables, None,
            out_features=1, in_features=16, group_size=16, selection_group_size=16,
        )
