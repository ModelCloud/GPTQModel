# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AffineQuant packed codec tests against independent byte and grid oracles."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.quantization import affinequant_codec as codec


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _oracle_pack(codes_rows, bits):
    packed_rows = []
    for row in codes_rows:
        byte_count = (len(row) * bits + 7) // 8
        buf = [0] * byte_count
        for index, code in enumerate(row):
            assert 0 <= code < (1 << bits)
            start = index * bits
            for bit in range(bits):
                if (code >> bit) & 1:
                    position = start + bit
                    buf[position // 8] |= 1 << (position % 8)
        packed_rows.append(buf)
    return packed_rows


def _oracle_unpack(packed_rows, columns, bits):
    rows = []
    for row in packed_rows:
        codes = []
        for index in range(columns):
            value = 0
            for bit in range(bits):
                position = index * bits + bit
                if (row[position // 8] >> (position % 8)) & 1:
                    value |= 1 << bit
            codes.append(value)
        rows.append(codes)
    return rows


def test_reference_asymmetric_bytes_and_roundtrip():
    weight = torch.tensor([[-4.0, -0.25, 0.25, 3.5]], dtype=torch.float32)
    grid = codec.encode_weight(weight, bits=4, group_size=4, sym=False)

    assert grid.scales.dtype == torch.float16
    assert grid.scales.tolist() == [[0.5]]
    assert grid.zeros_values.tolist() == [[8]]
    assert grid.zeros_packed.tolist() == [[0x08]]
    assert grid.codes.tolist() == [[0x80, 0xF8]]
    assert codec.unpack_codes(grid.codes, 1, 4, 4).tolist() == [[0, 8, 8, 15]]
    assert grid.decoded.tolist() == [[-4.0, 0.0, 0.0, 3.5]]

    decoded = codec.decode_weight(
        grid.codes,
        grid.scales,
        grid.zeros_packed,
        in_features=4,
        group_size=4,
        bits=4,
        sym=False,
    )
    assert decoded.dtype == torch.float32
    assert decoded.tolist() == [[-4.0, 0.0, 0.0, 3.5]]


def test_reference_symmetric_bytes_and_roundtrip():
    weight = torch.tensor([[-3.5, -0.25, 0.25, 3.5]], dtype=torch.float32)
    grid = codec.encode_weight(weight, bits=4, group_size=4, sym=True)

    assert grid.scales.tolist() == [[0.5]]
    assert grid.zeros_packed is None
    assert grid.zeros_values is None
    # round-half-to-even maps -0.5 and +0.5 to zero offset.
    assert codec.unpack_codes(grid.codes, 1, 4, 4).tolist() == [[0, 7, 7, 14]]
    assert grid.codes.tolist() == [[0x70, 0xE7]]
    assert grid.decoded.tolist() == [[-3.5, 0.0, 0.0, 3.5]]


@pytest.mark.parametrize("bits", codec.SUPPORTED_BITS)
def test_pack_unpack_matches_bit_oracle(bits):
    rows, columns = 3, 7
    generator = torch.Generator().manual_seed(bits)
    codes = torch.randint(0, 1 << bits, (rows, columns), generator=generator, dtype=torch.int64)
    packed = codec.pack_codes(codes, bits)
    assert packed.dtype == torch.uint8
    assert packed.tolist() == _oracle_pack(codes.tolist(), bits)
    unpacked = codec.unpack_codes(packed, rows, columns, bits)
    assert unpacked.dtype == torch.int64
    assert unpacked.tolist() == codes.tolist()
    assert unpacked.tolist() == _oracle_unpack(packed.tolist(), columns, bits)


def test_specific_packed_byte_layouts():
    assert codec.pack_codes(torch.tensor([[0, 1, 2, 3]]), 2).tolist() == [[0xE4]]
    assert codec.pack_codes(torch.tensor([[0, 8, 8, 15]]), 4).tolist() == [[0x80, 0xF8]]
    assert codec.pack_codes(torch.tensor([[0, 255]]), 8).tolist() == [[0, 255]]
    # 3-bit codes 0..7 occupy 24 bits across three bytes.
    assert codec.pack_codes(torch.arange(8).reshape(1, 8), 3).tolist() == [[0x88, 0xC6, 0xFA]]


def test_pack_rejects_invalid_values_and_dtypes():
    with pytest.raises(ValueError):
        codec.pack_codes(torch.tensor([[0, 4]]), 2)
    with pytest.raises(ValueError):
        codec.pack_codes(torch.tensor([[-1, 0]]), 2)
    with pytest.raises(ValueError):
        codec.pack_codes(torch.tensor([[0.0, 1.0]]), 2)
    with pytest.raises(ValueError):
        codec.pack_codes(torch.tensor([[0, 1]]), 5)


def test_unpack_rejects_wrong_shape_dtype_and_padding():
    valid = torch.tensor([[0x0F]], dtype=torch.uint8)
    assert codec.unpack_codes(valid, 1, 2, 2).tolist() == [[3, 3]]

    # Columns=2, bits=2 -> 4 payload bits; the upper nibble is padding.
    with pytest.raises(ValueError, match="padding"):
        codec.unpack_codes(torch.tensor([[0x1F]], dtype=torch.uint8), 1, 2, 2)
    with pytest.raises(ValueError):
        codec.unpack_codes(torch.tensor([[0x00]], dtype=torch.int64), 1, 2, 2)
    with pytest.raises(ValueError):
        codec.unpack_codes(torch.tensor([[1, 2]], dtype=torch.uint8), 1, 2, 2)
    with pytest.raises((ValueError, TypeError)):
        codec.unpack_codes(valid, 0, 2, 2)


def test_pack_unpack_values_roundtrip():
    values = torch.tensor([[0, 1, 2, 3, 1], [3, 2, 1, 0, 3]], dtype=torch.int64)
    packed = codec.pack_values(values, 2)
    assert packed.dtype == torch.uint8
    assert packed.shape == (2, codec.packed_zero_bytes(5, 2))
    unpacked = codec.unpack_values(packed, 2, 5, 2)
    assert unpacked.tolist() == values.tolist()
    with pytest.raises((ValueError, TypeError)):
        codec.pack_values(torch.tensor([[4, 0]]), 2)


def test_group_layouts():
    assert codec.group_widths(10, 4) == (4, 4, 2)
    assert codec.group_widths(10, 5) == (5, 5)
    assert codec.group_widths(10, 10) == (10,)
    assert codec.group_widths(10, 12) == (10,)
    assert codec.group_widths(10, -1) == (10,)
    assert codec.group_widths(10, None) == (10,)
    assert codec.group_count(10, 4) == 3
    assert codec.group_count(10, -1) == 1
    assert codec.group_count(10, 12) == 1
    assert codec.group_count(9, 4) == 3
    for bad in (0, -2, True, 1.5, "4"):
        with pytest.raises((ValueError, TypeError)):
            codec.validate_group_size(bad)
    assert codec.validate_group_size(None) is None
    assert codec.validate_group_size(-1) == -1
    assert codec.validate_group_size(4) == 4


def test_validate_bits_rejects_unsupported_widths():
    for bad in (1, 5, 16, True, 3.5):
        with pytest.raises((ValueError, TypeError)):
            codec.validate_bits(bad)


def test_tail_group_uses_only_valid_values():
    weight = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]], dtype=torch.float32)
    grid = codec.encode_weight(weight, bits=2, group_size=2, sym=False)
    assert grid.scales.shape == (1, 3)
    assert grid.zeros_values.shape == (1, 3)
    # Tail group holds only 5.0; scale = 5 / 3 read back as FP16.
    expected_tail_scale = torch.tensor(5.0 / 3.0, dtype=torch.float32).to(torch.float16)
    assert grid.scales[0, 2].item() == expected_tail_scale.item()
    assert grid.zeros_values[0, 2].item() == 0
    assert codec.unpack_codes(grid.codes, 1, 5, 2)[0, 4].item() == 3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", codec.SUPPORTED_BITS)
@pytest.mark.parametrize("sym", [True, False])
def test_encode_decode_roundtrip(device, bits, sym):
    torch.manual_seed(17 + bits)
    weight = (torch.randn(5, 11, dtype=torch.float32) * 1.7).to(device)
    # Make one complete group exactly zero for group_size=4.
    weight[1, 4:8] = 0.0
    for group_size in (4, -1):
        grid = codec.encode_weight(weight, bits=bits, group_size=group_size, sym=sym)
        assert grid.scales.device == weight.device
        assert grid.scales.dtype == torch.float16
        assert grid.codes.device == weight.device
        assert grid.codes.dtype == torch.uint8
        assert grid.decoded.device == weight.device
        assert grid.decoded.dtype == torch.float32
        assert bool(torch.isfinite(grid.decoded).all())

        decoded = codec.decode_weight(
            grid.codes,
            grid.scales,
            grid.zeros_packed,
            in_features=11,
            group_size=group_size,
            bits=bits,
            sym=sym,
        )
        assert decoded.device == weight.device
        assert decoded.dtype == torch.float32
        torch.testing.assert_close(decoded, grid.decoded, rtol=0, atol=0)

        groups = codec.group_count(11, group_size)
        codes = codec.unpack_codes(grid.codes, 5, 11, bits)
        assert int(codes.min()) >= 0
        assert int(codes.max()) <= (1 << bits) - 1
        step = 11 if group_size <= 0 else group_size
        group_of_col = torch.arange(11, device=device) // step
        scales = grid.scales.to(torch.float32)
        scale_cols = scales[:, group_of_col]
        if sym:
            zero = float((1 << (bits - 1)) - 1)
            expected = scale_cols * (codes.to(torch.float32) - zero)
        else:
            zeros = codec.unpack_values(grid.zeros_packed, 5, groups, bits)
            assert int(zeros.min()) >= 0
            assert int(zeros.max()) <= (1 << bits) - 1
            expected = scale_cols * (codes.to(torch.float32) - zeros[:, group_of_col].to(torch.float32))
        torch.testing.assert_close(decoded, expected, rtol=0, atol=0)
        if sym:
            assert grid.zeros_packed is None
        else:
            assert grid.zeros_packed is not None


def test_all_zero_group_and_one_sided_groups():
    weight = torch.tensor(
        [
            [0.0, 0.0, 0.25, 0.75],
            [0.0, 0.0, -0.5, -1.5],
        ],
        dtype=torch.float32,
    )
    for sym in (True, False):
        grid = codec.encode_weight(weight, bits=4, group_size=2, sym=sym)
        # First group is identically zero.
        assert grid.decoded[:, :2].tolist() == [[0.0, 0.0], [0.0, 0.0]]
        assert bool(torch.isfinite(grid.scales).all())
        assert bool((grid.scales > 0).all())
        if sym:
            assert grid.scales[0, 0].item() == 1.0
            assert grid.scales[1, 0].item() == 1.0
        else:
            assert grid.scales[0, 0].item() == 1.0
            assert grid.zeros_values[0, 0].item() == 0
        # One-sided positive group includes zero in its grid.
        assert grid.zeros_values is None if sym else grid.zeros_values[0, 1].item() == 0


def test_fp16_scale_readback_precedes_code_selection():
    weight = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    grid = codec.encode_weight(weight, bits=4, group_size=-1, sym=True)
    scale_fp16 = torch.tensor(1.0 / 7.0, dtype=torch.float32).to(torch.float16)
    scale_fp32 = scale_fp16.to(torch.float32)
    assert scale_fp16.item() != torch.tensor(1.0 / 7.0).item()
    assert grid.scales[0, 0].item() == scale_fp16.item()

    expected_codes = (torch.round(weight / scale_fp32) + 7).clamp(0, 15).to(torch.int64)
    assert codec.unpack_codes(grid.codes, 1, 2, 4).tolist() == expected_codes.tolist()
    expected_decoded = scale_fp32 * (expected_codes.to(torch.float32) - 7)
    torch.testing.assert_close(grid.decoded, expected_decoded, rtol=0, atol=0)


def test_nonfinite_and_overflow_inputs_are_rejected():
    for bad in (float("nan"), float("inf"), -float("inf")):
        weight = torch.tensor([[bad, 1.0]], dtype=torch.float32)
        with pytest.raises(ValueError):
            codec.encode_weight(weight, bits=4, group_size=-1, sym=False)


@pytest.mark.parametrize("sym", [False, True])
def test_positive_outlier_saturates_before_integer_conversion(sym):
    grid = codec.encode_weight(torch.tensor([[0.0, 1e30]]), bits=4, group_size=-1, sym=sym)
    codes = codec.unpack_codes(grid.codes, 1, 2, 4)
    assert codes.tolist() == [[7 if sym else 0, 15]]
    assert grid.decoded[0, 0] == 0
    assert grid.decoded[0, 1] > 0


def test_validate_tensors_accepts_valid_and_rejects_corruption():
    weight = torch.randn(4, 7, dtype=torch.float32)
    for sym in (True, False):
        grid = codec.encode_weight(weight, bits=4, group_size=3, sym=sym)
        codec.validate_tensors(
            grid.codes,
            grid.scales,
            grid.zeros_packed,
            in_features=7,
            out_features=4,
            group_size=3,
            bits=4,
            sym=sym,
        )
        # The `sim` keyword is accepted as an alias for `sym`.
        codec.validate_tensors(
            grid.codes,
            grid.scales,
            grid.zeros_packed,
            in_features=7,
            out_features=4,
            group_size=3,
            bits=4,
            sim=sym,
        )
        # Wrong shapes, dtypes, ranges and padding are rejected.
        with pytest.raises(ValueError):
            codec.validate_tensors(
                grid.codes[:, :1],
                grid.scales,
                grid.zeros_packed,
                in_features=7,
                out_features=4,
                group_size=3,
                bits=4,
                sym=sym,
            )
        with pytest.raises(ValueError):
            codec.validate_tensors(
                grid.codes,
                grid.scales.to(torch.float32),
                grid.zeros_packed,
                in_features=7,
                out_features=4,
                group_size=3,
                bits=4,
                sym=sym,
            )
        bad_scales = grid.scales.clone()
        bad_scales[0, 0] = float("inf")
        with pytest.raises(ValueError):
            codec.validate_tensors(
                grid.codes,
                bad_scales,
                grid.zeros_packed,
                in_features=7,
                out_features=4,
                group_size=3,
                bits=4,
                sym=sym,
            )
        if not sym:
            with pytest.raises(ValueError):
                codec.validate_tensors(
                    grid.codes,
                    grid.scales,
                    None,
                    in_features=7,
                    out_features=4,
                    group_size=3,
                    bits=4,
                    sym=sym,
                )
            # Three groups of 4 bits need 12 bits; the second byte's upper
            # nibble is padding.
            bad_zeros = grid.zeros_packed.clone()
            bad_zeros[0, 1] |= 0xF0
            with pytest.raises(ValueError, match="padding"):
                codec.validate_tensors(
                    grid.codes,
                    grid.scales,
                    bad_zeros,
                    in_features=7,
                    out_features=4,
                    group_size=3,
                    bits=4,
                    sym=sym,
                )


def test_payload_bytes_and_stored_bpw_arithmetic():
    assert codec.packed_bytes(4, 4) == 2
    assert codec.packed_bytes(7, 3) == 3
    assert codec.packed_bytes(1, 8) == 1
    assert codec.packed_zero_bytes(1, 4) == 1
    assert codec.packed_zero_bytes(3, 2) == 1
    assert codec.packed_zero_bytes(9, 4) == 5

    out_features, in_features = 4096, 4096
    groups = 32
    code_bytes = out_features * codec.packed_bytes(in_features, 4)
    scale_bytes = out_features * groups * 2
    zero_bytes = out_features * codec.packed_zero_bytes(groups, 4)
    assert codec.payload_bytes(out_features, in_features, 128, 4, True) == code_bytes + scale_bytes
    assert codec.payload_bytes(out_features, in_features, 128, 4, False) == (code_bytes + scale_bytes + zero_bytes)
    assert codec.stored_bpw(out_features, in_features, 128, 4, True) == pytest.approx(
        8 * (code_bytes + scale_bytes) / (in_features * out_features)
    )
    assert codec.stored_bpw(out_features, in_features, 128, 4, False, include_inverse=True) == pytest.approx(
        8 * (code_bytes + scale_bytes + zero_bytes + in_features * in_features * 2) / (in_features * out_features)
    )
    assert codec.stored_bpw(
        out_features,
        in_features,
        128,
        4,
        False,
        include_inverse=True,
        inverse_layout="diagonal",
    ) == pytest.approx(
        8 * (code_bytes + scale_bytes + zero_bytes + in_features * 2) / (in_features * out_features)
    )
    assert codec.stored_bpw(
        out_features, in_features, 128, 4, True, include_shift=True, include_bias=True
    ) == pytest.approx(
        8 * (code_bytes + scale_bytes + in_features * 2 + out_features * 4) / (in_features * out_features)
    )
    # Small grouped case with tail group.
    assert codec.payload_bytes(2, 7, 4, 3, False) == 2 * 3 + 2 * 2 * 2 + 2 * 1
    # The inverse transform is [in_features, in_features], not
    # [out_features, in_features], so a non-square projection covers it.
    assert codec.stored_bpw(7, 3, 2, 4, False, include_inverse=True) == pytest.approx(
        8 * (codec.payload_bytes(7, 3, 2, 4, False) + 3 * 3 * 2) / (7 * 3)
    )
    assert codec.stored_bpw(
        7, 3, 2, 4, False, include_inverse=True, inverse_layout="diagonal"
    ) == pytest.approx(
        8 * (codec.payload_bytes(7, 3, 2, 4, False) + 3 * 2) / (7 * 3)
    )
    with pytest.raises(ValueError):
        codec.stored_bpw(7, 3, 2, 4, False, include_inverse=True, inverse_layout="vector")


def test_chunked_streams_match_small_oracle(monkeypatch):
    monkeypatch.setattr(codec, "_CHUNK_ELEMENTS", 3)
    generator = torch.Generator().manual_seed(5)
    codes = torch.randint(0, 16, (5, 7), generator=generator, dtype=torch.int64)
    packed = codec.pack_codes(codes, 4)
    assert packed.tolist() == _oracle_pack(codes.tolist(), 4)
    assert codec.unpack_codes(packed, 5, 7, 4).tolist() == codes.tolist()

    values = torch.tensor([[0, 1, 2, 3, 1], [3, 2, 1, 0, 3]], dtype=torch.int64)
    packed_values = codec.pack_values(values, 2)
    assert codec.unpack_values(packed_values, 2, 5, 2).tolist() == values.tolist()

    weight = torch.randn(4, 7, dtype=torch.float32, generator=generator)
    grid = codec.encode_weight(weight, bits=4, group_size=3, sym=False)
    decoded = codec.decode_weight(
        grid.codes,
        grid.scales,
        grid.zeros_packed,
        in_features=7,
        group_size=3,
        bits=4,
        sym=False,
    )
    torch.testing.assert_close(decoded, grid.decoded, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_asymmetric_zero_fits_after_fp16_scale_rounding(device):
    # The nearest FP16 scale rounds down enough that the ideal zero rounds to 256.
    weight = torch.tensor([[-255 * 1.004e-5, 0.0]], device=device)
    grid = codec.encode_weight(weight, bits=8, group_size=-1, sym=False)
    assert grid.scales.item() == 169 * 2**-24
    assert grid.zeros_packed.tolist() == [[254]]
    assert grid.codes.tolist() == [[0, 254]]
    assert grid.decoded.tolist() == [[-254 * grid.scales.item(), 0.0]]


def test_asymmetric_scale_cap_still_rejects_unreachable_zero():
    with pytest.raises(ValueError, match="zero point out of range"):
        codec.encode_weight(torch.tensor([[-1e30, 0.0]]), bits=8, group_size=-1, sym=False)
