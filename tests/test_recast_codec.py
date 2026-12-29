# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""ReCast uniform codec (recast-uniform-v1) against independent scalar oracles."""

from __future__ import annotations

import random
import struct

import pytest
import torch

from gptqmodel.quantization import recast_codec as codec


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _f32(value):
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _oracle_pack_bits(codes_rows, bits):
    packed = []
    for row in codes_rows:
        buf = bytearray((len(row) * bits + 7) // 8)
        for index, code in enumerate(row):
            assert 0 <= code < (1 << bits)
            position = index * bits
            for bit in range(bits):
                if (code >> bit) & 1:
                    buf[(position + bit) // 8] |= 1 << ((position + bit) % 8)
        packed.append(list(buf))
    return packed


def _oracle_unpack_bits(packed_rows, in_features, bits):
    codes = []
    for row in packed_rows:
        out = []
        for index in range(in_features):
            value = 0
            for bit in range(bits):
                position = index * bits + bit
                value |= ((row[position // 8] >> (position % 8)) & 1) << bit
            out.append(value)
        codes.append(out)
    return codes


def _oracle_pack_ternary(codes_rows):
    packed = []
    for row in codes_rows:
        out = bytearray((len(row) + 4) // 5)
        for start in range(0, len(row), 5):
            value = 0
            for offset, code in enumerate(row[start : start + 5]):
                assert code in (0, 1, 2)
                value += code * (3 ** offset)
            out[start // 5] = value
        packed.append(list(out))
    return packed


def _oracle_decode(codes_rows, scales, zeros, group_size, mode, bits):
    width = len(codes_rows[0])
    step = width if group_size is None or group_size <= 0 else group_size
    z0 = 1 << (bits - 1) if mode == "signed" else 1
    rows = []
    for row_index, row in enumerate(codes_rows):
        decoded = []
        for index, code in enumerate(row):
            group = index // step
            scale = float(scales[row_index][group])
            zero = z0 if zeros is None else float(zeros[row_index][group])
            decoded.append(_f32(scale * (code - zero)))
        rows.append(decoded)
    return rows


def test_reference_signed_bytes_and_mirror_decode():
    codes = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
    packed = codec.pack_recast_codes(codes, bits=2, mode="signed")
    assert packed.tolist() == [[0xE4]]

    scales = torch.tensor([[0.5]], dtype=torch.float16)
    decoded = codec.decode_recast_weight(
        packed,
        scales,
        None,
        in_features=4,
        group_size=-1,
        bits=2,
        mode="signed",
        dtype=torch.float32,
    )
    assert decoded.tolist() == [[-1.0, -0.5, 0.0, 0.5]]
    assert scales.view(torch.uint8).tolist() == [[0x00, 0x38]]

    # A group whose chosen zero is z0 - 1 is stored as mirrored codes with a
    # negated scale so every group decodes with the fixed zero z0 = 2.
    stored_codes, stored_scales = codec.canonical_to_signed_storage(
        codes,
        torch.tensor([[0.5]], dtype=torch.float16),
        torch.tensor([[1.0]], dtype=torch.float16),
        bits=2,
    )
    assert stored_codes.tolist() == [[3, 2, 1, 0]]
    assert stored_scales.tolist() == [[-0.5]]
    stored_packed = codec.pack_recast_codes(stored_codes, bits=2, mode="signed")
    assert stored_packed.tolist() == [[0x1B]]
    assert stored_scales.view(torch.uint8).tolist() == [[0x00, 0xB8]]
    mirrored = codec.decode_recast_weight(
        stored_packed,
        stored_scales,
        None,
        in_features=4,
        group_size=-1,
        bits=2,
        mode="signed",
        dtype=torch.float32,
    )
    assert mirrored.tolist() == [[-0.5, 0.0, 0.5, 1.0]]

    # X=[1,2,3,4] over the ordinary and mirrored rows decodes to [0, 5].
    two_rows = torch.stack(
        [
            codec.decode_recast_weight(
                packed,
                scales,
                None,
                in_features=4,
                group_size=-1,
                bits=2,
                mode="signed",
            )[0],
            mirrored[0],
        ]
    )
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    out = torch.nn.functional.linear(x, two_rows)
    assert out.tolist() == [[0.0, 5.0]]


def test_ternary_reference_bytes_and_rejection():
    codes = torch.tensor([[0, 1, 2, 0, 1]], dtype=torch.int64)
    packed = codec.pack_recast_codes(codes, bits=2, mode="ternary")
    assert packed.tolist() == [[0x66]]
    unpacked = codec.unpack_recast_codes(
        packed, out_features=1, in_features=5, bits=2, mode="ternary"
    )
    assert unpacked.tolist() == codes.tolist()

    for invalid in (0xF3, 0xFF, 0xF4):
        bad = torch.tensor([[invalid]], dtype=torch.uint8)
        with pytest.raises(ValueError):
            codec.unpack_recast_codes(
                bad, out_features=1, in_features=5, bits=2, mode="ternary"
            )

    # A partial final byte holds only r trits, so bytes >= 3**r are invalid.
    partial = torch.tensor([[0x66]], dtype=torch.uint8)
    with pytest.raises(ValueError):
        codec.unpack_recast_codes(
            partial, out_features=1, in_features=2, bits=2, mode="ternary"
        )
    valid_partial = torch.tensor([[8]], dtype=torch.uint8)
    assert codec.unpack_recast_codes(
        valid_partial, out_features=1, in_features=2, bits=2, mode="ternary"
    ).tolist() == [[2, 2]]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("mode", "byte", "message"), (
    ("signed", 0x10, "non-zero padding bits"),
    ("ternary", 9, "partial byte"),
    ("ternary", 243, "full byte"),
))
def test_decode_rejects_invalid_packed_values(device, mode, byte, message):
    scales = torch.ones((1, 1), device=device, dtype=torch.float16)
    packed = torch.tensor([[byte]], device=device, dtype=torch.uint8)
    with pytest.raises(ValueError, match=message):
        codec.decode_recast_weight(
            packed, scales, None, in_features=2, group_size=-1, bits=2, mode=mode
        )


def test_payload_bytes_and_bpw():
    signed = codec.recast_payload_bytes(4096, 4096, 128, 2, "signed")
    asym = codec.recast_payload_bytes(4096, 4096, 128, 2, "asymmetric")
    ternary = codec.recast_payload_bytes(4096, 4096, 128, 2, "ternary")
    assert signed == 4_456_448
    assert asym == 4_718_592
    assert ternary == 3_620_864
    assert codec.recast_stored_bpw(4096, 4096, 128, 2, "signed") == pytest.approx(2.125)
    assert codec.recast_stored_bpw(4096, 4096, 128, 2, "asymmetric") == pytest.approx(2.25)
    assert codec.recast_stored_bpw(4096, 4096, 128, 2, "ternary") == pytest.approx(
        1.7265625
    )
    # Whole-row groups and a partial trailing group still count only real columns.
    assert codec.recast_group_count(129, 128) == 2
    assert codec.recast_packed_bytes(129, 2, "signed") == 33
    assert codec.recast_packed_bytes(129, 2, "ternary") == 26


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", (2, 3, 4))
@pytest.mark.parametrize("columns", (1, 2, 3, 5, 6, 7, 8, 9, 129))
def test_bit_pack_roundtrip(device, bits, columns):
    limit = 1 << bits
    generator = random.Random(1000 + bits * 17 + columns)
    rows = [[generator.randrange(limit) for _ in range(columns)] for _ in range(3)]
    codes = torch.tensor(rows, dtype=torch.int64, device=device)
    packed = codec.pack_recast_codes(codes, bits=bits, mode="signed")
    assert packed.dtype == torch.uint8
    assert packed.shape == (3, (columns * bits + 7) // 8)
    assert packed.tolist() == _oracle_pack_bits(rows, bits)
    unpacked = codec.unpack_recast_codes(
        packed, out_features=3, in_features=columns, bits=bits, mode="signed"
    )
    assert unpacked.tolist() == rows


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("columns", (1, 2, 3, 4, 5, 6, 7, 8, 9, 129))
def test_ternary_pack_roundtrip(device, columns):
    generator = random.Random(2000 + columns)
    rows = [[generator.randrange(3) for _ in range(columns)] for _ in range(2)]
    codes = torch.tensor(rows, dtype=torch.int64, device=device)
    packed = codec.pack_recast_codes(codes, bits=2, mode="ternary")
    assert packed.shape == (2, (columns + 4) // 5)
    assert packed.tolist() == _oracle_pack_ternary(rows)
    unpacked = codec.unpack_recast_codes(
        packed, out_features=2, in_features=columns, bits=2, mode="ternary"
    )
    assert unpacked.tolist() == rows


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("mode", ("signed", "asymmetric", "ternary"))
def test_decode_and_encode_match_scalar_oracle(device, mode):
    bits = 2
    columns, group_size, rows = 7, 4, 3
    generator = random.Random(3000 + len(mode))
    limit = 2 if mode == "ternary" else (1 << bits) - 1
    codes_rows = [
        [generator.randrange(limit + 1) for _ in range(columns)] for _ in range(rows)
    ]
    if mode == "signed":
        scales_rows = [[0.5, -0.25] for _ in range(rows)]
        zeros = None
    elif mode == "asymmetric":
        scales_rows = [[0.5, 0.25] for _ in range(rows)]
        zeros_rows = [[1.5, 0.5] for _ in range(rows)]
        zeros = torch.tensor(zeros_rows, dtype=torch.float16, device=device)
    else:
        scales_rows = [[0.5, 0.25] for _ in range(rows)]
        zeros = None
    scales = torch.tensor(scales_rows, dtype=torch.float16, device=device)
    codes = torch.tensor(codes_rows, dtype=torch.int64, device=device)
    packed = codec.pack_recast_codes(codes, bits=bits, mode=mode)
    decoded = codec.decode_recast_weight(
        packed,
        scales,
        zeros,
        in_features=columns,
        group_size=group_size,
        bits=bits,
        mode=mode,
        dtype=torch.float32,
    )
    zeros_oracle = None if zeros is None else zeros.cpu().tolist()
    expected = _oracle_decode(
        codes_rows, scales.cpu().tolist(), zeros_oracle, group_size, mode, bits
    )
    assert decoded.cpu().tolist() == expected

    weight = torch.tensor(
        [
            [0.1, 0.4, -0.2, 0.7, 0.3, -0.6, 0.2],
            [0.2, -0.3, 0.5, 0.1, 0.6, -0.4, 0.0],
            [-0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
        ],
        dtype=torch.float32,
        device=device,
    )
    encoded = codec.encode_recast_codes(
        weight, scales, zeros, group_size=group_size, bits=bits, mode=mode
    )
    # Round-trip the encoded codes through the codec and verify each code
    # equals the nearest grid point under round-half-to-even.
    step = columns if group_size <= 0 else group_size
    z0 = 1 << (bits - 1) if mode == "signed" else 1
    expected_codes = []
    for row_index in range(rows):
        row_codes = []
        for index in range(columns):
            group = index // step
            scale = float(scales[row_index, group].cpu())
            zero = (
                float(zeros[row_index, group].cpu()) if zeros is not None else z0
            )
            value = float(weight[row_index, index].cpu()) / scale + zero
            code = round(value)
            code = max(0, min(limit, code))
            row_codes.append(code)
        expected_codes.append(row_codes)
    assert encoded.cpu().tolist() == expected_codes


def test_encode_round_half_to_even():
    bits = 3
    weight = torch.tensor([[0.25, 0.75, -0.25, -0.75]], dtype=torch.float32)
    scales = torch.tensor([[0.5]], dtype=torch.float16)
    # z0 = 4: 0.25/0.5+4 = 4.5 -> 4, 0.75/0.5+4 = 5.5 -> 6,
    # -0.25/0.5+4 = 3.5 -> 4, -0.75/0.5+4 = 2.5 -> 2.
    codes = codec.encode_recast_codes(
        weight, scales, None, group_size=-1, bits=bits, mode="signed"
    )
    assert codes.tolist() == [[4, 6, 4, 2]]


def test_asymmetric_half_step_zero_decode():
    codes = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
    packed = codec.pack_recast_codes(codes, bits=2, mode="asymmetric")
    scales = torch.tensor([[0.5]], dtype=torch.float16)
    zeros = torch.tensor([[1.5]], dtype=torch.float16)
    decoded = codec.decode_recast_weight(
        packed,
        scales,
        zeros,
        in_features=4,
        group_size=-1,
        bits=2,
        mode="asymmetric",
        dtype=torch.float32,
    )
    assert decoded.tolist() == [[-0.75, -0.25, 0.25, 0.75]]


def test_validation_rejects_corruption():
    good = torch.zeros((2, 1), dtype=torch.uint8)
    scales = torch.ones((2, 1), dtype=torch.float16)

    assert codec.validate_recast_tensors(
        good, scales, None, in_features=4, group_size=-1, bits=2, mode="signed"
    ) is None
    bad_padding = torch.tensor([[0xE4 | 0x80]], dtype=torch.uint8)
    with pytest.raises(ValueError):
        codec.validate_recast_tensors(
            bad_padding, scales[:1], None, in_features=3, group_size=-1, bits=2, mode="signed"
        )
    with pytest.raises(ValueError):
        codec.validate_recast_tensors(
            good,
            torch.zeros((2, 1), dtype=torch.float16),
            None,
            in_features=4,
            group_size=-1,
            bits=2,
            mode="signed",
        )
    with pytest.raises(ValueError):
        codec.validate_recast_tensors(
            good,
            scales,
            torch.full((2, 1), 4.0, dtype=torch.float16),
            in_features=4,
            group_size=-1,
            bits=2,
            mode="asymmetric",
        )
    with pytest.raises(ValueError):
        codec.validate_recast_tensors(
            good,
            torch.full((2, 1), float("nan"), dtype=torch.float16),
            None,
            in_features=4,
            group_size=-1,
            bits=2,
            mode="signed",
        )
    with pytest.raises(ValueError):
        codec.validate_recast_tensors(
            good,
            torch.tensor([[0.5]], dtype=torch.float16),
            None,
            in_features=4,
            group_size=-1,
            bits=2,
            mode="signed",
            out_features=2,
        )


def test_signed_storage_canonical_roundtrip():
    canonical_codes = torch.tensor([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=torch.int64)
    scales = torch.tensor([[0.5], [0.25]], dtype=torch.float16)
    zeros = torch.tensor([[1.0], [2.0]], dtype=torch.float16)
    stored_codes, stored_scales = codec.canonical_to_signed_storage(
        canonical_codes, scales, zeros, bits=2
    )
    assert stored_scales.tolist() == [[-0.5], [0.25]]
    recovered_codes, recovered_scales, recovered_zeros = (
        codec.signed_storage_to_canonical(stored_codes, stored_scales, bits=2)
    )
    assert recovered_codes.tolist() == canonical_codes.tolist()
    assert recovered_scales.tolist() == scales.tolist()
    assert recovered_zeros.tolist() == zeros.tolist()


def test_mode_validation_and_packed_size_errors():
    assert codec.recast_mode_for(sym=True, ternary=False, bits=2) == "signed"
    assert codec.recast_mode_for(sym=False, ternary=False, bits=2) == "asymmetric"
    assert codec.recast_mode_for(sym=True, ternary=True, bits=2) == "ternary"
    with pytest.raises((ValueError, TypeError)):
        codec.recast_mode_for(sym=False, ternary=True, bits=2)
    with pytest.raises((ValueError, TypeError)):
        codec.recast_mode_for(sym=True, ternary=True, bits=3)
    with pytest.raises((ValueError, TypeError)):
        codec.recast_mode_for(sym=True, ternary=False, bits=5)
    with pytest.raises((ValueError, TypeError)):
        codec.pack_recast_codes(
            torch.tensor([[0, 1, 2, 3]], dtype=torch.int64), bits=2, mode="ternary"
        )
    with pytest.raises((ValueError, TypeError)):
        codec.pack_recast_codes(
            torch.tensor([[0, 4]], dtype=torch.int64), bits=2, mode="signed"
        )
    with pytest.raises(ValueError):
        codec.recast_payload_bytes(4, 4, 0, 2, "signed")
