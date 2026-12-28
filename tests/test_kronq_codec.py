# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""KronQ packed codec (kronq-v1) against independent byte and grid oracles."""

import pytest
import torch

from gptqmodel.quantization import kronq_codec as codec


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def test_bits_and_packed_geometry():
    assert codec.SUPPORTED_BITS == (2, 4)
    assert codec.KRONQ_LAYOUT_VERSION == "kronq-v1"
    assert codec.codes_per_byte(2) == 4
    assert codec.codes_per_byte(4) == 2
    with pytest.raises(ValueError):
        codec.codes_per_byte(3)

    assert codec.packed_bytes(8, 4) == 4
    assert codec.packed_bytes(8, 2) == 2
    with pytest.raises(ValueError):
        codec.packed_bytes(3, 4)
    with pytest.raises(ValueError):
        codec.packed_bytes(6, 2)


def test_group_count_and_stored_bpw():
    assert codec.group_count(32, -1) == 1
    assert codec.group_count(32, None) == 1
    assert codec.group_count(32, 16) == 2
    assert codec.group_count(33, 16) == 3

    # Paper Appendix B byte accounting for m = n = 4096.
    assert codec.payload_bytes(4096, 4096, -1, 4) == 8421376
    assert codec.stored_bpw(4096, 4096, -1, 4) == pytest.approx(4.015625)
    assert codec.payload_bytes(4096, 4096, -1, 2) == 4227072
    assert codec.stored_bpw(4096, 4096, -1, 2) == pytest.approx(2.015625)
    assert codec.payload_bytes(4096, 4096, 128, 4) == 8945664
    assert codec.stored_bpw(4096, 4096, 128, 4) == pytest.approx(4.265625)


def test_hand_computed_packed_bytes():
    # Low-order code first: W2 [0,1,2,3] -> 0xE4; W4 [1,14] -> 0xE1.
    codes2 = torch.tensor([[0, 1, 2, 3]], dtype=torch.uint8)
    packed2 = codec.pack_codes(codes2, 2)
    assert packed2.dtype == torch.uint8
    assert packed2.tolist() == [[0xE4]]
    assert codec.unpack_codes(packed2, 1, 4, 2).tolist() == [[0, 1, 2, 3]]

    codes4 = torch.tensor([[1, 14]], dtype=torch.uint8)
    packed4 = codec.pack_codes(codes4, 4)
    assert packed4.tolist() == [[0xE1]]
    assert codec.unpack_codes(packed4, 1, 2, 4).tolist() == [[1, 14]]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", [2, 4])
def test_pack_unpack_roundtrip(device, bits):
    per_byte = 8 // bits
    width = per_byte * 3
    codes = torch.randint(
        0, 1 << bits, (5, width), dtype=torch.int64, device=device
    ).to(torch.uint8)
    packed = codec.pack_codes(codes, bits)
    assert packed.shape == (5, 3)
    unpacked = codec.unpack_codes(packed, 5, width, bits)
    assert unpacked.dtype == torch.uint8
    assert torch.equal(unpacked, codes)


def test_pack_rejects_out_of_range_and_unaligned_widths():
    with pytest.raises(ValueError):
        codec.pack_codes(torch.tensor([[0, 4, 0, 0]], dtype=torch.uint8), 2)
    with pytest.raises(ValueError):
        codec.pack_codes(torch.tensor([[-1, 0, 0, 0]], dtype=torch.int32), 2)
    with pytest.raises(ValueError):
        codec.pack_codes(torch.zeros((2, 3), dtype=torch.uint8), 4)
    with pytest.raises(ValueError):
        codec.pack_codes(torch.zeros((2, 6), dtype=torch.uint8), 2)
    with pytest.raises(TypeError):
        codec.pack_codes(torch.zeros((2, 4), dtype=torch.float32), 4)


def test_unpack_validates_shape_dtype_and_bits():
    packed = torch.zeros((2, 2), dtype=torch.uint8)
    with pytest.raises(TypeError):
        codec.unpack_codes(packed.to(torch.int32), 2, 4, 4)
    with pytest.raises(ValueError):
        codec.unpack_codes(packed, 2, 5, 4)
    with pytest.raises(ValueError):
        codec.unpack_codes(packed, 2, 6, 4)
    with pytest.raises(ValueError):
        codec.unpack_codes(torch.zeros((2, 2), dtype=torch.uint8), 2, 6, 4)
    with pytest.raises(ValueError):
        codec.unpack_codes(torch.zeros((4, 2), dtype=torch.uint8), 3, 4, 4)


def test_encode_affine_round_half_to_even_and_clamp():
    # scale 0.5, zero 1: grid is -0.5, 0, 0.5, 1.
    weight = torch.tensor(
        [[-2.0, -0.25, 0.25, 0.75, 1.5, 0.0]], dtype=torch.float64
    )
    scale = torch.tensor([0.5], dtype=torch.float64)
    zero = torch.tensor([1.0], dtype=torch.float64)
    codes = codec.encode_affine(weight, scale, zero, bits=2)
    # round(w / 0.5) + 1, rounded first then shifted:
    # -2 -> -4 + 1 = -3 -> clamp 0; -0.25 -> 0 + 1 = 1;
    # 0.25 -> 0 + 1 = 1; 0.75 -> 2 + 1 = 3; 1.5 -> 3 + 1 = 4 -> clamp 3;
    # 0 -> 0 + 1 = 1.
    assert codes.tolist() == [[0, 1, 1, 3, 3, 1]]

    decoded = codec.decode_affine(codes, scale, zero, bits=2)
    expected = torch.tensor(
        [[-0.5, 0.0, 0.0, 1.0, 1.0, 0.0]], dtype=torch.float64
    )
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)


def test_encode_adds_zero_after_rounding():
    # w=1.5, s=1, z=1: round(1.5)+1 = 2+1 = 3, not round(2.5) = 2.
    codes = codec.encode_affine(
        torch.tensor([[1.5, 2.5, -2.5]], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
        bits=2,
    )
    assert codes.tolist() == [[3, 3, 0]]


def test_encode_decode_grouped_with_gid():
    weight = torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float64)
    scales = torch.tensor([[0.5, 1.0]], dtype=torch.float64)
    zeros = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    gid = torch.tensor([0, 1, 0, 1], dtype=torch.int32)
    codes = codec.encode_affine(weight, scales, zeros, bits=2, gid=gid, group_size=2)
    # Group 0: round(0.5 / 0.5) + 1 = 2.
    # Group 1: round(0.5 / 1.0) + 0 = 0.
    assert codes.tolist() == [[2, 0, 2, 0]]
    decoded = codec.decode_affine(codes, scales, zeros, bits=2, gid=gid, group_size=2)
    expected = torch.tensor([[0.5, 0.0, 0.5, 0.0]], dtype=torch.float64)
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)


def test_decode_kronq_weight_and_recover_codes():
    packed = torch.tensor([[0xE4]], dtype=torch.uint8)
    scale = torch.tensor([0.5], dtype=torch.float16)
    zero = torch.tensor([1.0], dtype=torch.float16)
    decoded = codec.decode_kronq_weight(
        packed, scale, zero, bits=2, in_features=4, out_features=1, group_size=-1
    )
    expected = torch.tensor([[-0.5, 0.0, 0.5, 1.0]], dtype=torch.float32)
    torch.testing.assert_close(decoded, expected, rtol=0, atol=1e-6)

    recovered = codec.recover_codes(decoded, scale, zero, bits=2, group_size=-1)
    assert recovered.tolist() == [[0, 1, 2, 3]]


def test_recover_codes_clamps_out_of_grid_values():
    weight = torch.tensor([[10.0, -10.0, 0.0]], dtype=torch.float32)
    scale = torch.tensor([0.5], dtype=torch.float16)
    zero = torch.tensor([1.0], dtype=torch.float16)
    codes = codec.recover_codes(weight, scale, zero, bits=2, group_size=-1)
    assert codes.tolist() == [[3, 0, 1]]


def _valid_tensors():
    out_features, in_features = 4, 8
    return {
        "packed": torch.zeros((out_features, in_features // 2), dtype=torch.uint8),
        "scale": torch.ones((out_features, 1), dtype=torch.float16),
        "zero": torch.zeros((out_features, 1), dtype=torch.float16),
        "in_mul": torch.ones((in_features,), dtype=torch.float16),
        "out_mul": torch.ones((out_features,), dtype=torch.float16),
    }


def test_validate_kronq_tensors_accepts_and_rejects():
    valid = _valid_tensors()
    for rotation in ("hadamard", "none"):
        codec.validate_kronq_tensors(
            valid["packed"], valid["scale"], valid["zero"],
            input_mul=valid["in_mul"], output_mul=valid["out_mul"],
            in_features=8, out_features=4, bits=4, group_size=-1,
            rotation=rotation,
        )

    def expect_error(**overrides):
        args = dict(valid)
        args.update(overrides)
        with pytest.raises(ValueError):
            codec.validate_kronq_tensors(
                args["packed"], args["scale"], args["zero"],
                input_mul=args["in_mul"], output_mul=args["out_mul"],
                in_features=8, out_features=4, bits=4, group_size=-1,
                rotation="hadamard",
            )

    expect_error(scale=torch.ones((4, 1), dtype=torch.float32))
    expect_error(scale=torch.tensor([[1.0], [1.0], [1.0], [0.0]], dtype=torch.float16))
    expect_error(scale=torch.tensor([[1.0], [1.0], [float("nan")], [1.0]], dtype=torch.float16))
    expect_error(zero=torch.tensor([[0.0], [0.0], [16.0], [0.0]], dtype=torch.float16))
    expect_error(in_mul=torch.ones((7,), dtype=torch.float16))
    expect_error(out_mul=torch.ones((5,), dtype=torch.float16))
    expect_error(in_mul=torch.full((8,), float("inf"), dtype=torch.float16))
    expect_error(packed=torch.zeros((4, 3), dtype=torch.uint8))

    # Grouped layout requires a valid int32 gid and grouped scale shape.
    grouped_scale = torch.ones((4, 2), dtype=torch.float16)
    grouped_zero = torch.zeros((4, 2), dtype=torch.float16)
    gid = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.int32)
    codec.validate_kronq_tensors(
        valid["packed"], grouped_scale, grouped_zero,
        input_mul=valid["in_mul"], output_mul=valid["out_mul"],
        gid=gid, in_features=8, out_features=4, bits=4, group_size=4,
        rotation="hadamard",
    )
    for bad_gid in (
        gid.to(torch.int64),
        torch.tensor([0, 1, 0, 1, 0, 1, 0, 2], dtype=torch.int32),
        gid[:-1],
    ):
        with pytest.raises(ValueError):
            codec.validate_kronq_tensors(
                valid["packed"], grouped_scale, grouped_zero,
                input_mul=valid["in_mul"], output_mul=valid["out_mul"],
                gid=bad_gid, in_features=8, out_features=4, bits=4,
                group_size=4, rotation="hadamard",
            )
    with pytest.raises(ValueError):
        codec.validate_kronq_tensors(
            valid["packed"], grouped_scale, grouped_zero,
            input_mul=valid["in_mul"], output_mul=valid["out_mul"],
            gid=None, in_features=8, out_features=4, bits=4,
            group_size=4, rotation="hadamard",
        )
