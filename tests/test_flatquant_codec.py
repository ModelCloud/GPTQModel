# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""FlatQuant packed codec tests against independent byte and grid oracles."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.quantization import flatquant_codec as codec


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


def _round_even(value):
    return float(round(float(value)))


def test_codec_constants_and_factor_helpers():
    assert codec.LAYOUT_ID == "flatquant-v1"
    assert codec.SUPPORTED_BITS == (2, 3, 4, 8)
    assert codec.SUPPORTED_ACT_BITS == (2, 3, 4, 8, 16)
    assert codec.group_widths(16, 8) == (8, 8)
    assert codec.group_widths(17, 8) == (8, 8, 1)
    assert codec.group_widths(16, -1) == (16,)
    assert codec.group_widths(16, 64) == (16,)
    assert codec.group_count(17, 8) == 3
    assert codec.packed_bytes(17, 4) == 9
    assert codec.packed_bytes(16, 8) == 16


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


def test_symmetric_encode_reference_values():
    weight = torch.tensor([[-3.5, -0.25, 0.25, 3.5]], dtype=torch.float32)
    grid = codec.encode_weight(weight, bits=4, group_size=4)

    assert grid.scales.dtype == torch.float16
    assert grid.scales.tolist() == [[0.5]]
    assert grid.codes.dtype == torch.uint8
    # Signed codes [-7, 0, 0, 7] map to unsigned [1, 8, 8, 15] and pack low-first.
    assert grid.codes.tolist() == [[0x81, 0xF8]]
    assert codec.unpack_codes(grid.codes, 1, 4, 4).tolist() == [[1, 8, 8, 15]]
    assert grid.decoded.tolist() == [[-3.5, 0.0, 0.0, 3.5]]

    decoded = codec.decode_weight(
        grid.codes,
        grid.scales,
        in_features=4,
        group_size=4,
        bits=4,
    )
    assert decoded.dtype == torch.float32
    assert decoded.tolist() == [[-3.5, 0.0, 0.0, 3.5]]


def test_two_bit_ties_and_negative_endpoint():
    # qmax=1, scale=2: -1/2 -> -0.5 ties to 0; 2/2 -> 1.
    weight = torch.tensor([[-1.0, 0.0, 1.0, 2.0]], dtype=torch.float32)
    grid = codec.encode_weight(weight, bits=2, group_size=-1)
    assert grid.scales.tolist() == [[2.0]]
    # unsigned codes: 2, 2, 2, 3
    assert grid.codes.tolist() == [[0xEA]]
    assert grid.decoded.tolist() == [[0.0, 0.0, 0.0, 2.0]]

    # A negative value whose magnitude equals the group peak maps to the
    # negative code -qmax, i.e. unsigned code 1 after the signed offset.
    low = torch.tensor([[-4.0, 0.0, 0.0]], dtype=torch.float32)
    low_grid = codec.encode_weight(low, bits=4, group_size=-1)
    # scale = max(4, 1e-5) / 7
    assert float(low_grid.scales[0, 0]) == pytest.approx(4.0 / 7.0, rel=1e-3)
    assert codec.unpack_codes(low_grid.codes, 1, 3, 4).tolist()[0][0] == 1


def test_zero_group_and_scale_readback():
    zeros = torch.zeros((2, 8), dtype=torch.float32)
    grid = codec.encode_weight(zeros, bits=4, group_size=8)
    assert (grid.scales > 0).all()
    assert torch.isfinite(grid.scales).all()
    assert torch.equal(grid.decoded, torch.zeros((2, 8)))

    weight = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    grid = codec.encode_weight(weight, bits=4, group_size=2)
    expected_scale = torch.tensor(1.0 / 7.0, dtype=torch.float32).to(torch.float16)
    assert grid.scales[0, 0] == expected_scale
    readback = float(expected_scale.float())
    expected_codes = torch.clamp(torch.round(weight / readback), -8, 7)
    torch.testing.assert_close(
        grid.decoded,
        expected_codes * readback,
        rtol=0,
        atol=1e-6,
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", [2, 3, 4, 8])
@pytest.mark.parametrize("group_size", [-1, 3, 8])
def test_encode_decode_matches_scalar_oracle(device, bits, group_size):
    rows = [
        [-1.5, 0.5, 1.5, -0.5, 0.0, 0.25, -0.75, 2.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2],
    ]
    weight = torch.tensor(rows, dtype=torch.float32, device=device)
    columns = weight.shape[1]
    step = columns if group_size <= 0 or group_size >= columns else group_size
    qmax = (1 << (bits - 1)) - 1
    lower = -(qmax + 1)
    grid = codec.encode_weight(weight, bits=bits, group_size=group_size)
    assert grid.scales.device.type == weight.device.type

    expected_decoded = []
    expected_scales = []
    for row in rows:
        decoded_row = []
        scale_row = []
        for start in range(0, columns, step):
            part = row[start : start + step]
            peak = max(abs(v) for v in part)
            raw = max(peak, 1e-5) / qmax
            scale16 = torch.tensor(raw, dtype=torch.float32).to(torch.float16)
            assert float(scale16) > 0.0
            readback = float(scale16.float())
            scale_row.append(readback)
            for value in part:
                code = min(qmax, max(lower, _round_even(value / readback)))
                decoded_row.append(readback * code)
        expected_decoded.append(decoded_row)
        expected_scales.append(scale_row)
    torch.testing.assert_close(
        grid.scales.float().cpu(),
        torch.tensor(expected_scales, dtype=torch.float32),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        grid.decoded.cpu(),
        torch.tensor(expected_decoded, dtype=torch.float32),
        rtol=1e-6,
        atol=1e-6,
    )
    roundtrip = codec.decode_weight(
        grid.codes,
        grid.scales,
        in_features=columns,
        group_size=group_size,
        bits=bits,
    )
    torch.testing.assert_close(roundtrip, grid.decoded, rtol=0, atol=0)


def test_encode_and_decode_validation():
    weight = torch.ones(2, 4)
    for bits in (1, 5, 6, 7, 16, True):
        with pytest.raises((ValueError, TypeError)):
            codec.encode_weight(weight, bits=bits, group_size=4)
    for group_size in (0, -2, True):
        with pytest.raises((ValueError, TypeError)):
            codec.encode_weight(weight, bits=4, group_size=group_size)
    with pytest.raises((ValueError, TypeError)):
        codec.encode_weight(torch.tensor([[float("nan"), 1.0]]), bits=4, group_size=2)
    with pytest.raises(ValueError):
        codec.encode_weight(torch.ones(4), bits=4, group_size=2)

    grid = codec.encode_weight(weight, bits=4, group_size=4)
    odd = codec.encode_weight(torch.ones(2, 3), bits=4, group_size=3)
    with pytest.raises(ValueError, match="padding"):
        bad = odd.codes.clone()
        bad[0, -1] |= 0x10  # 3 columns * 4 bits leaves the high nibble as padding
        codec.unpack_codes(bad, 2, 3, 4)
    with pytest.raises(ValueError, match="float16"):
        codec.decode_weight(grid.codes, grid.scales.float(), in_features=4, group_size=4, bits=4)
    with pytest.raises(ValueError, match="positive"):
        codec.decode_weight(grid.codes, torch.zeros_like(grid.scales), in_features=4, group_size=4, bits=4)


def test_validate_tensors_and_act_bits():
    for bits in (2, 3, 4, 8):
        assert codec.validate_bits(bits) == bits
    for a_bits in (2, 3, 4, 8, 16):
        assert codec.validate_act_bits(a_bits) == a_bits
    for bad in (1, 5, 16, True):
        with pytest.raises((ValueError, TypeError)):
            codec.validate_bits(bad)
    for bad in (1, 5, 32, True):
        with pytest.raises((ValueError, TypeError)):
            codec.validate_act_bits(bad)

    grid = codec.encode_weight(torch.randn(4, 8), bits=4, group_size=4)
    codec.validate_tensors(grid.codes, grid.scales, in_features=8, out_features=4, group_size=4, bits=4)
    with pytest.raises((ValueError, TypeError)):
        codec.validate_tensors(grid.codes, grid.scales[:, :1], in_features=8, out_features=4, group_size=4, bits=4)
    with pytest.raises(ValueError, match="uint8"):
        codec.validate_tensors(
            grid.codes.to(torch.int16), grid.scales, in_features=8, out_features=4, group_size=4, bits=4
        )


def test_payload_bytes_and_stored_bpw():
    # 8 x 16 projection, group 8, 4-bit codes, Kronecker 4x4:
    # codes 8*8=64, scales 8*2*2=32, left 4*4*2=32, right 32, diag 16*2=32,
    # activation clip 2*2=4 => 196 bytes; with FP32 bias 32 => 228.
    assert codec.payload_bytes(8, 16, 8, 4, left_size=4, right_size=4, a_bits=4, bias=False) == 196
    assert codec.payload_bytes(8, 16, 8, 4, left_size=4, right_size=4, a_bits=4, bias=True) == 228
    assert codec.stored_bpw(8, 16, 8, 4, left_size=4, right_size=4, a_bits=4, bias=True) == pytest.approx(
        8 * 228 / (8 * 16)
    )
    with pytest.raises(ValueError, match="left_size"):
        codec.payload_bytes(8, 16, 8, 4, left_size=3, right_size=4, a_bits=4)
    with pytest.raises((ValueError, TypeError)):
        codec.payload_bytes(8, 16, 8, 4, left_size=4, right_size=4, a_bits=5)
