# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""CDQuant affine codec (cdquant-affine-v1) against independent scalar oracles."""

import random
import struct
from fractions import Fraction

import pytest
import torch

from gptqmodel.quantization import cdquant_codec as codec


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
SUPPORTED_BITS = (2, 3, 4)


def _f32(value):
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _device_type(device):
    return torch.device(device).type


def _oracle_pack(codes_rows, bits):
    packed = []
    for row in codes_rows:
        buf = bytearray((len(row) * bits + 7) // 8)
        for i, code in enumerate(row):
            assert 0 <= code < (1 << bits)
            pos = i * bits
            for bit in range(bits):
                if (code >> bit) & 1:
                    buf[(pos + bit) // 8] |= 1 << ((pos + bit) % 8)
        packed.append(list(buf))
    return packed


def _oracle_unpack(packed_rows, in_features, bits):
    codes = []
    for row in packed_rows:
        out = []
        for i in range(in_features):
            value = 0
            for bit in range(bits):
                pos = i * bits + bit
                value |= ((row[pos // 8] >> (pos % 8)) & 1) << bit
            out.append(value)
        codes.append(out)
    return codes


def _oracle_encode(weight_rows, scale_rows, offset_rows, bits, group_size, work):
    max_code = (1 << bits) - 1
    width = len(weight_rows[0]) if weight_rows else 0
    step = width if group_size is None or group_size <= 0 else group_size
    encoded = []
    for row_index, row in enumerate(weight_rows):
        codes = []
        for i, w in enumerate(row):
            group = i // step
            a = scale_rows[row_index][group]
            b = offset_rows[row_index][group]
            if work == "float64":
                quotient = (w - b) / a
            else:
                quotient = _f32(_f32(w - b) / a)
            code = round(quotient)
            if code < 0:
                code = 0
            elif code > max_code:
                code = max_code
            codes.append(code)
        encoded.append(codes)
    return encoded


def _oracle_decode(codes_rows, scale_rows, offset_rows, group_size, dtype):
    width = len(codes_rows[0]) if codes_rows else 0
    step = width if group_size is None or group_size <= 0 else group_size
    decoded = []
    for row_index, codes in enumerate(codes_rows):
        out = []
        for i, q in enumerate(codes):
            group = i // step
            a = scale_rows[row_index][group]
            b = offset_rows[row_index][group]
            if dtype == torch.float32:
                out.append(_f32(_f32(a * q) + b))
            else:
                out.append(a * q + b)
        decoded.append(out)
    return decoded


def _decode_fixture(device):
    rows, width, bits, group_size = 4, 7, 3, 4
    groups = (width + group_size - 1) // group_size
    codes_rows = [
        [0, 1, 2, 3, 4, 5, 6],
        [7, 6, 5, 4, 3, 2, 1],
        [2, 0, 3, 1, 6, 4, 5],
        [0, 0, 1, 1, 2, 2, 3],
    ]
    scale_rows = [
        [0.5, 0.25] if groups == 2 else [0.5, 0.25, 1.0]
        for _ in range(rows)
    ]
    offset_rows = [
        [-0.75, 0.25] if groups == 2 else [-0.75, 0.25, -0.125]
        for _ in range(rows)
    ]
    packed = torch.tensor(
        _oracle_pack(codes_rows, bits), dtype=torch.uint8, device=device
    )
    scales = torch.tensor(scale_rows, dtype=torch.float16, device=device)
    offsets = torch.tensor(offset_rows, dtype=torch.float16, device=device)
    return packed, scales, offsets, rows, width, bits, group_size, codes_rows


def test_layout_constants():
    assert codec.LAYOUT_ID == "cdquant-affine-v1"
    assert codec.LAYOUT_VERSION == 1
    assert codec.SUPPORTED_BITS == SUPPORTED_BITS


@pytest.mark.parametrize("device", DEVICES)
def test_reference_byte_fixture(device):
    codes = torch.tensor([[0, 1, 7, 2]], dtype=torch.uint8, device=device)
    packed = codec.pack_codes(codes, 3)
    assert packed.dtype == torch.uint8
    assert packed.device.type == _device_type(device)
    assert packed.shape == (1, 2)
    assert packed.cpu().tolist() == [[0xC8, 0x05]]

    assert list(struct.pack("<e", 0.5)) == [0x00, 0x38]
    assert list(struct.pack("<e", -0.75)) == [0x00, 0xBA]
    scales = torch.tensor([[0.5]], dtype=torch.float16, device=device)
    offsets = torch.tensor([[-0.75]], dtype=torch.float16, device=device)
    if device == "cpu":
        assert scales.view(torch.uint8).tolist() == [[0x00, 0x38]]
        assert offsets.view(torch.uint8).tolist() == [[0x00, 0xBA]]

    expected = [[-0.75, -0.25, 2.75, 0.25]]
    for dtype in (torch.float32, torch.float64):
        decoded = codec.decode_affine(
            packed, scales, offsets, 1, 4, 3, 4, dtype=dtype
        )
        assert decoded.dtype == dtype
        assert decoded.device.type == _device_type(device)
        assert decoded.cpu().tolist() == expected

    assert codec.payload_bytes(1, 4, 4, 3) == 6
    assert Fraction(8 * codec.payload_bytes(1, 4, 4, 3), 4) == 12


@pytest.mark.parametrize("bits", SUPPORTED_BITS)
@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 7, 8, 9, 11, 15, 16, 17, 31, 33])
def test_packed_bytes_formula(bits, width):
    assert codec.packed_bytes(width, bits) == (width * bits + 7) // 8


@pytest.mark.parametrize(
    "in_features,group_size,expected",
    [
        (4096, None, 1),
        (4096, -1, 1),
        (4096, 0, 1),
        (4096, 128, 32),
        (10, 4, 3),
        (9, 3, 3),
        (1, 1, 1),
        (5, 10, 1),
        (8, 8, 1),
        (7, 8, 1),
        (3, -2, 1),
    ],
)
def test_num_groups(in_features, group_size, expected):
    assert codec.num_groups(in_features, group_size) == expected


@pytest.mark.parametrize("bits", SUPPORTED_BITS)
@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 7, 8, 9, 17, 129])
def test_payload_bytes_formula(bits, width):
    for rows in (1, 3, 17):
        for group_size in (None, -1, 0, 1, 4, 128, 256):
            groups = (
                1
                if group_size is None or group_size <= 0
                else (width + group_size - 1) // group_size
            )
            expected = rows * ((width * bits + 7) // 8) + 4 * rows * groups
            assert codec.payload_bytes(rows, width, group_size, bits) == expected


@pytest.mark.parametrize(
    "bits,expected_bytes,expected_bpw",
    [
        (2, 4718592, Fraction(9, 4)),
        (3, 6815744, Fraction(13, 4)),
        (4, 8912896, Fraction(17, 4)),
    ],
)
def test_exact_bpw_formula_for_g128(bits, expected_bytes, expected_bpw):
    m = d = 4096
    payload = codec.payload_bytes(m, d, 128, bits)
    assert payload == expected_bytes
    assert Fraction(8 * payload, m * d) == expected_bpw


@pytest.mark.parametrize("group_size", [None, -1, 0])
@pytest.mark.parametrize("bits", SUPPORTED_BITS)
def test_single_group_bpw_per_row(bits, group_size):
    m = d = 4096
    payload = codec.payload_bytes(m, d, group_size, bits)
    assert Fraction(8 * payload, m * d) == Fraction(bits) + Fraction(1, 128)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", SUPPORTED_BITS)
@pytest.mark.parametrize(
    "width", [1, 2, 3, 4, 5, 7, 8, 9, 11, 15, 16, 17, 31, 33]
)
def test_pack_unpack_round_trip(device, bits, width):
    rng = random.Random(1000 + 100 * bits + width)
    rows = [
        [rng.randrange(1 << bits) for _ in range(width)]
        for _ in range(3)
    ]
    rows[0][0] = 0
    rows[0][-1] = (1 << bits) - 1
    codes = torch.tensor(rows, dtype=torch.uint8, device=device)
    packed = codec.pack_codes(codes, bits)
    assert packed.dtype == torch.uint8
    assert packed.device.type == _device_type(device)
    assert packed.shape == (3, codec.packed_bytes(width, bits))
    assert packed.cpu().tolist() == _oracle_pack(rows, bits)
    unpacked = codec.unpack_codes(packed, 3, width, bits)
    assert unpacked.dtype == torch.uint8
    assert unpacked.device.type == _device_type(device)
    assert unpacked.cpu().tolist() == rows


@pytest.mark.parametrize("device", DEVICES)
def test_pack_codes_accepts_integer_dtypes(device):
    rows = [[0, 1, 3, 2]]
    expected = _oracle_pack(rows, 2)
    for dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        codes = torch.tensor(rows, dtype=dtype, device=device)
        packed = codec.pack_codes(codes, 2)
        assert packed.cpu().tolist() == expected


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "bits,width", [(2, 1), (2, 3), (3, 1), (3, 4), (4, 1), (4, 3)]
)
def test_padding_rejection(device, bits, width):
    rows = [[i % (1 << bits) for i in range(width)]]
    packed_rows = _oracle_pack(rows, bits)
    total_bits = width * bits
    bytes_per_row = len(packed_rows[0])
    assert bytes_per_row * 8 > total_bits
    packed = torch.tensor(packed_rows, dtype=torch.uint8, device=device)
    assert codec.unpack_codes(packed, 1, width, bits).cpu().tolist() == rows

    for pos in range(total_bits, bytes_per_row * 8):
        bad_rows = [list(packed_rows[0])]
        bad_rows[0][pos // 8] |= 1 << (pos % 8)
        bad = torch.tensor(bad_rows, dtype=torch.uint8, device=device)
        with pytest.raises(ValueError):
            codec.unpack_codes(bad, 1, width, bits)
        assert codec.unpack_codes(
            bad, 1, width, bits, check_padding=False
        ).cpu().tolist() == rows


@pytest.mark.parametrize(
    "bits,width", [(2, 1), (2, 3), (3, 1), (3, 4), (4, 1), (4, 3)]
)
def test_unpack_ignores_padding_bits_and_matches_oracle(bits, width):
    rows = [[i % (1 << bits) for i in range(width)]]
    packed_rows = _oracle_pack(rows, bits)
    total_bits = width * bits
    bytes_per_row = len(packed_rows[0])
    for pos in range(total_bits, bytes_per_row * 8):
        packed_rows[0][pos // 8] |= 1 << (pos % 8)
    packed = torch.tensor(packed_rows, dtype=torch.uint8)
    got = codec.unpack_codes(packed, 1, width, bits, check_padding=False)
    assert got.cpu().tolist() == _oracle_unpack(packed_rows, width, bits)
    assert got.cpu().tolist() == rows


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "bits,in_features,group_size",
    [
        (2, 1, None),
        (3, 3, 4),
        (4, 5, 2),
        (2, 8, -1),
        (3, 9, 4),
        (4, 12, 0),
        (2, 17, 8),
        (3, 7, 3),
        (4, 5, 8),
    ],
)
def test_encode_decode_round_trip_with_tail_groups(
    device, bits, in_features, group_size
):
    rows = 4
    groups = (
        1
        if group_size is None or group_size <= 0
        else (in_features + group_size - 1) // group_size
    )
    rng = random.Random(4000 + 100 * bits + in_features * 7 + groups)
    weight_rows = [
        [rng.randrange(-24, 25) / 8.0 for _ in range(in_features)]
        for _ in range(rows)
    ]
    scale_choices = [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0]
    offset_choices = [-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0]
    scale_rows = [
        [rng.choice(scale_choices) for _ in range(groups)]
        for _ in range(rows)
    ]
    offset_rows = [
        [rng.choice(offset_choices) for _ in range(groups)]
        for _ in range(rows)
    ]
    weight = torch.tensor(weight_rows, dtype=torch.float32, device=device)
    scales = torch.tensor(scale_rows, dtype=torch.float16, device=device)
    offsets = torch.tensor(offset_rows, dtype=torch.float16, device=device)

    stored_scales = scales.cpu().tolist()
    stored_offsets = offsets.cpu().tolist()
    expected_codes = _oracle_encode(
        weight_rows, stored_scales, stored_offsets, bits, group_size, "float32"
    )
    codes = codec.encode_affine(weight, scales, offsets, group_size, bits)
    assert codes.dtype == torch.uint8
    assert codes.device.type == _device_type(device)
    assert codes.cpu().tolist() == expected_codes

    packed = codec.pack_codes(codes, bits)
    assert packed.cpu().tolist() == _oracle_pack(expected_codes, bits)
    for dtype in (torch.float32, torch.float64):
        decoded = codec.decode_affine(
            packed, scales, offsets, rows, in_features, bits, group_size,
            dtype=dtype,
        )
        assert decoded.dtype == dtype
        assert decoded.cpu().tolist() == _oracle_decode(
            expected_codes, stored_scales, stored_offsets, group_size, dtype
        )
    default_decoded = codec.decode_affine(
        packed, scales, offsets, rows, in_features, bits, group_size
    )
    assert default_decoded.dtype == torch.float32


@pytest.mark.parametrize("device", DEVICES)
def test_encode_round_half_to_even_boundaries(device):
    prev_half = _f32(0.5 - 2**-25)
    next_half = _f32(0.5 + 2**-24)
    prev_1_5 = _f32(1.5 - 2**-23)
    next_1_5 = _f32(1.5 + 2**-23)
    prev_2_5 = _f32(2.5 - 2**-22)
    next_2_5 = _f32(2.5 + 2**-22)
    values = [
        -1.0, -0.5, -0.25, 0.0, 0.25, prev_half, 0.5, next_half,
        1.0, prev_1_5, 1.5, next_1_5, 2.0, prev_2_5, 2.5, next_2_5,
        3.0, 3.5, 4.0,
    ]
    expected = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3]
    for weight_dtype, work in (
        (torch.float32, "float32"),
        (torch.float64, "float64"),
    ):
        weight = torch.tensor([values], dtype=weight_dtype, device=device)
        scales = torch.ones((1, 1), dtype=torch.float16, device=device)
        offsets = torch.zeros((1, 1), dtype=torch.float16, device=device)
        codes = codec.encode_affine(weight, scales, offsets, None, 2)
        assert codes.cpu().tolist() == [expected]
        oracle = _oracle_encode(
            weight.cpu().tolist(),
            scales.cpu().tolist(),
            offsets.cpu().tolist(),
            2,
            None,
            work,
        )
        assert oracle == [expected]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "weight_dtype,work",
    [
        (torch.float16, "float32"),
        (torch.bfloat16, "float32"),
        (torch.float32, "float32"),
        (torch.float64, "float64"),
    ],
)
def test_encode_preserves_weight_dtype_and_matches_oracle(
    device, weight_dtype, work
):
    bits, width, group_size, rows = 3, 9, 4, 2
    groups = (width + group_size - 1) // group_size
    rng = random.Random(9000 + width)
    weight_rows = [
        [rng.randrange(-16, 17) / 8.0 for _ in range(width)]
        for _ in range(rows)
    ]
    scale_rows = [
        [rng.choice([0.0625, 0.125, 0.25, 0.5, 1.0]) for _ in range(groups)]
        for _ in range(rows)
    ]
    offset_rows = [
        [rng.choice([-0.5, -0.25, 0.0, 0.25, 0.5]) for _ in range(groups)]
        for _ in range(rows)
    ]
    weight = torch.tensor(weight_rows, dtype=weight_dtype, device=device)
    before = weight.clone()
    scales = torch.tensor(scale_rows, dtype=torch.float16, device=device)
    offsets = torch.tensor(offset_rows, dtype=torch.float16, device=device)

    codes = codec.encode_affine(weight, scales, offsets, group_size, bits)
    assert codes.dtype == torch.uint8
    assert weight.dtype == weight_dtype
    assert torch.equal(weight, before)

    stored_weight = weight.cpu().tolist()
    stored_scales = scales.cpu().tolist()
    stored_offsets = offsets.cpu().tolist()
    expected = _oracle_encode(
        stored_weight, stored_scales, stored_offsets, bits, group_size, work
    )
    assert codes.cpu().tolist() == expected

    packed = codec.pack_codes(codes, bits)
    decoded = codec.decode_affine(
        packed, scales, offsets, rows, width, bits, group_size
    )
    assert decoded.cpu().tolist() == _oracle_decode(
        expected, stored_scales, stored_offsets, group_size, torch.float32
    )


@pytest.mark.parametrize("device", DEVICES)
def test_decode_rows_slices_match_full_and_oracle(device):
    packed, scales, offsets, rows, width, bits, group_size, codes_rows = (
        _decode_fixture(device)
    )
    stored_scales = scales.cpu().tolist()
    stored_offsets = offsets.cpu().tolist()
    for dtype in (torch.float32, torch.float64):
        full = codec.decode_affine(
            packed, scales, offsets, rows, width, bits, group_size, dtype=dtype
        )
        oracle = _oracle_decode(
            codes_rows, stored_scales, stored_offsets, group_size, dtype
        )
        assert full.cpu().tolist() == oracle
        for start, stop in ((0, 0), (0, 4), (4, 4), (1, 3), (2, 4), (3, 3)):
            part = codec.decode_affine(
                packed, scales, offsets, rows, width, bits, group_size,
                dtype=dtype, start=start, stop=stop,
            )
            assert part.dtype == dtype
            assert part.shape == (stop - start, width)
            assert torch.equal(part, full[start:stop])
            assert part.cpu().tolist() == oracle[start:stop]
        tail = codec.decode_affine(
            packed, scales, offsets, rows, width, bits, group_size,
            dtype=dtype, start=2,
        )
        assert torch.equal(tail, full[2:])


@pytest.mark.parametrize("device", DEVICES)
def test_decode_dtype_validation(device):
    packed, scales, offsets, rows = _decode_fixture(device)[:4]
    width, bits, group_size = 7, 3, 4
    for bad_dtype in (torch.float16, torch.bfloat16, torch.int32):
        with pytest.raises(ValueError):
            codec.decode_affine(
                packed, scales, offsets, rows, width, bits, group_size,
                dtype=bad_dtype,
            )
    good = codec.decode_affine(
        packed, scales, offsets, rows, width, bits, group_size,
        dtype=torch.float64,
    )
    assert good.dtype == torch.float64


@pytest.mark.parametrize("device", DEVICES)
def test_decode_invalid_start_stop(device):
    packed, scales, offsets, rows = _decode_fixture(device)[:4]
    width, bits, group_size = 7, 3, 4
    for start, stop in (
        (-1, None),
        (0, rows + 1),
        (3, 2),
        (1.0, 2),
        (0, True),
        (None, 2),
    ):
        with pytest.raises(ValueError):
            codec.decode_affine(
                packed, scales, offsets, rows, width, bits, group_size,
                start=start, stop=stop,
            )
    valid = codec.decode_affine(
        packed, scales, offsets, rows + 0, width, bits, group_size,
        start=0, stop=rows,
    )
    assert valid.shape == (rows, width)


@pytest.mark.parametrize("device", DEVICES)
def test_decode_does_not_cache_dense_weight(device):
    packed, scales, offsets, rows = _decode_fixture(device)[:4]
    width, bits, group_size = 7, 3, 4
    expected = codec.decode_affine(
        packed, scales, offsets, rows + 0, width, bits, group_size
    )
    first = codec.decode_affine(
        packed, scales, offsets, rows + 0, width, bits, group_size
    )
    second = codec.decode_affine(packed, scales, offsets, rows, 7, 3, 4)
    assert first.data_ptr() != second.data_ptr()
    assert first.data_ptr() != expected.data_ptr()
    assert first.data_ptr() != scales.data_ptr()
    first.fill_(123.0)
    third = codec.decode_affine(packed, scales, offsets, rows, 7, 3, 4)
    assert torch.equal(third, expected)
    scaled = (scales.float() * 2.0).to(torch.float16)
    updated = codec.decode_affine(packed, scaled, offsets, rows, 7, 3, 4)
    assert not torch.equal(updated, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_decode_invalid_packed_tensors(device):
    packed, scales, offsets, rows, width, bits, group_size, _ = (
        _decode_fixture(device)
    )
    control = codec.decode_affine(
        packed, scales, offsets, rows, width, bits, group_size
    )
    assert control.shape == (rows, width)

    bad_tensors = [
        packed.to(torch.int8),
        packed.to(torch.int32),
        packed.flatten(),
        packed.unsqueeze(0),
        packed[:, :-1],
        torch.cat([packed, packed[:, :1]], dim=1),
        packed[: rows - 1],
        packed.tolist(),
    ]
    for bad in bad_tensors:
        with pytest.raises(ValueError):
            codec.decode_affine(
                bad, scales, offsets, rows, width, bits, group_size
            )

    for bad_bits in (0, 1, 5, 8, -1, True):
        with pytest.raises(ValueError):
            codec.decode_affine(
                packed, scales, offsets, rows, width, bad_bits, group_size
            )
    for out_features, in_features in ((-1, width), (rows, 0), (rows, -1)):
        with pytest.raises(ValueError):
            codec.decode_affine(
                packed, scales, offsets, out_features, in_features, bits,
                group_size,
            )


@pytest.mark.parametrize("device", DEVICES)
def test_decode_invalid_scale_and_offset_tensors(device):
    packed, scales, offsets, rows, width, bits, group_size, _ = (
        _decode_fixture(device)
    )
    codec.decode_affine(packed, scales, offsets, rows, width, bits, group_size)

    for bad_scales in (
        scales.to(torch.float32),
        scales.to(torch.int32),
        scales[:, :-1],
        scales[: rows - 1],
        scales.flatten(),
    ):
        with pytest.raises(ValueError):
            codec.decode_affine(
                packed, bad_scales, offsets, rows, width, bits, group_size
            )
    for bad_offsets in (
        offsets.to(torch.float32),
        offsets.to(torch.int32),
        offsets[:, :-1],
        offsets[: rows - 1],
        offsets.flatten(),
    ):
        with pytest.raises(ValueError):
            codec.decode_affine(
                packed, scales, bad_offsets, rows, width, bits, group_size
            )

    for value in (float("nan"), float("inf"), float("-inf"), 0.0, -0.5, -0.0):
        bad = scales.clone()
        bad[0, 0] = value
        with pytest.raises(ValueError):
            codec.decode_affine(
                packed, bad, offsets, rows, width, bits, 4
            )
    for value in (float("nan"), float("inf"), float("-inf")):
        bad = offsets.clone()
        bad[0, 0] = value
        with pytest.raises(ValueError):
            codec.decode_affine(
                packed, scales, bad, rows, width, bits, 4
            )


@pytest.mark.parametrize("device", DEVICES)
def test_encode_invalid_inputs(device):
    weight = torch.zeros((2, 4), dtype=torch.float32, device=device)
    scales = torch.ones((2, 2), dtype=torch.float16, device=device)
    offsets = torch.zeros((2, 2), dtype=torch.float16, device=device)
    control = codec.encode_affine(weight, scales, offsets, 2, 2)
    assert control.cpu().tolist() == [[0, 0, 0, 0], [0, 0, 0, 0]]

    for bad_bits in (0, 1, 5, 8, -1, True):
        with pytest.raises(ValueError):
            codec.encode_affine(weight, scales, offsets, 2, bad_bits)
    for bad_weight in (
        weight.flatten(),
        weight.unsqueeze(0),
        weight.to(torch.int32),
        weight.to(torch.bool),
        weight.to(torch.complex64),
        weight.tolist(),
    ):
        with pytest.raises(ValueError):
            codec.encode_affine(bad_weight, scales, offsets, 2, 2)

    nan_weight = weight.clone()
    nan_weight[0, 0] = float("nan")
    inf_weight = weight.clone()
    inf_weight[0, 0] = float("inf")
    for bad_weight in (nan_weight, inf_weight):
        with pytest.raises(ValueError):
            codec.encode_affine(bad_weight, scales, offsets, 2, 2)

    for bad_scales in (
        scales[:, :-1],
        scales[:1],
        scales.flatten(),
        scales.to(torch.int32),
        scales.to(torch.bool),
    ):
        with pytest.raises(ValueError):
            codec.encode_affine(weight, bad_scales, offsets, 2, 2)
    for bad_offsets in (
        offsets[:, :-1],
        offsets[:1],
        offsets.flatten(),
        offsets.to(torch.int32),
        offsets.to(torch.bool),
    ):
        with pytest.raises(ValueError):
            codec.encode_affine(weight, scales, bad_offsets, 2, 2)

    for value in (float("nan"), float("inf"), float("-inf"), 0.0, -0.5, -0.0):
        bad = scales.clone()
        bad[0, 0] = value
        with pytest.raises(ValueError):
            codec.encode_affine(weight, bad, offsets, 2, 2)
    for value in (float("nan"), float("inf"), float("-inf")):
        bad = offsets.clone()
        bad[0, 0] = value
        with pytest.raises(ValueError):
            codec.encode_affine(weight, scales, bad, 2, 2)
    for bad_group in ("2", 2.5, True):
        with pytest.raises(ValueError):
            codec.encode_affine(weight, scales, offsets, bad_group, 2)


@pytest.mark.parametrize("device", DEVICES)
def test_pack_invalid_inputs(device):
    good = torch.zeros((1, 4), dtype=torch.uint8, device=device)
    for bad_bits in (0, 1, 5, 8, -1, True):
        with pytest.raises(ValueError):
            codec.pack_codes(good, bad_bits)
    for bad in (
        good.flatten(),
        good.unsqueeze(0),
        good.to(torch.float32),
        good.to(torch.bool),
        good.to(torch.complex64),
        good[:, :0],
        good.tolist(),
    ):
        with pytest.raises(ValueError):
            codec.pack_codes(bad, 2)
    for bits in SUPPORTED_BITS:
        over = torch.tensor([[1 << bits, 0, 0, 0]], dtype=torch.int64, device=device)
        with pytest.raises(ValueError):
            codec.pack_codes(over, bits)
    negative = torch.tensor([[-1, 0, 0, 0]], dtype=torch.int32, device=device)
    with pytest.raises(ValueError):
        codec.pack_codes(negative, 2)
    high_u8 = torch.tensor([[255, 0, 0, 0]], dtype=torch.uint8, device=device)
    with pytest.raises(ValueError):
        codec.pack_codes(high_u8, 4)


@pytest.mark.parametrize("device", DEVICES)
def test_unpack_invalid_inputs(device):
    packed = torch.zeros((2, 2), dtype=torch.uint8, device=device)
    assert codec.unpack_codes(packed, 2, 4, 3).cpu().tolist() == [
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ]
    for bad_bits in (0, 1, 5, 8, -1, True):
        with pytest.raises(ValueError):
            codec.unpack_codes(packed, 2, 4, bad_bits)
    for bad in (
        packed.to(torch.int8),
        packed.to(torch.float32),
        packed.flatten(),
        packed.unsqueeze(0),
        packed[:, :-1],
        torch.cat([packed, packed[:, :1]], dim=1),
        packed[:1],
        packed.tolist(),
    ):
        with pytest.raises(ValueError):
            codec.unpack_codes(bad, 2, 4, 3)
    for out_features, in_features in ((-1, 4), (2, 0), (2, -1)):
        with pytest.raises(ValueError):
            codec.unpack_codes(packed, out_features, in_features, 3)


def test_formula_validation_errors():
    for bad_bits in (0, 1, 5, 8, -1, None, True):
        with pytest.raises(ValueError):
            codec.packed_bytes(4, bad_bits)
        with pytest.raises(ValueError):
            codec.payload_bytes(1, 4, None, bad_bits)
    for in_features in (0, -1):
        with pytest.raises(ValueError):
            codec.packed_bytes(in_features, 2)
        with pytest.raises(ValueError):
            codec.num_groups(in_features, 4)
        with pytest.raises(ValueError):
            codec.payload_bytes(1, in_features, None, 2)
    for out_features in (0, -1):
        with pytest.raises(ValueError):
            codec.payload_bytes(out_features, 4, None, 2)
    for bad_group in ("4", 4.5, True):
        with pytest.raises(ValueError):
            codec.num_groups(4, bad_group)
        with pytest.raises(ValueError):
            codec.payload_bytes(1, 4, bad_group, 2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cross_device_tensors_rejected():
    packed_cpu, scales_cpu, offsets_cpu, rows, width, bits, group_size, _ = (
        _decode_fixture("cpu")
    )
    packed_gpu, scales_gpu, offsets_gpu, *_ = _decode_fixture("cuda")
    with pytest.raises(ValueError):
        codec.decode_affine(
            packed_cpu, scales_gpu, offsets_gpu, rows, width, bits, group_size
        )
    weight_gpu = torch.zeros((2, 4), dtype=torch.float32, device="cuda")
    scales_cpu = torch.ones((2, 2), dtype=torch.float16, device="cpu")
    offsets_cpu = torch.zeros((2, 2), dtype=torch.float16, device="cpu")
    with pytest.raises(ValueError):
        codec.encode_affine(weight_gpu, scales_cpu, offsets_cpu, 2, 2)
