# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""DuQuant packed codec and storage contract tests."""

from __future__ import annotations

import struct

import pytest
import torch

from gptqmodel.quantization import duquant_codec as codec


def _fp16_bytes(value: float) -> bytes:
    return struct.pack("<e", value)


def test_golden_bytes_decode():
    packed = torch.tensor([[0xF0, 0x87]], dtype=torch.uint8)
    delta = torch.tensor([0.5], dtype=torch.float16)
    zero = torch.tensor([2], dtype=torch.int16)
    decoded = codec.decode_weight(packed, delta, zero, in_features=4)
    expected = torch.tensor([[-1.0, 6.5, 2.5, 3.0]], dtype=torch.float32)
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)
    assert delta.view(torch.uint8).tolist() == [0x00, 0x38]
    assert zero.view(torch.uint8).tolist() == [0x02, 0x00]


def test_pack_codes_even_low_odd_high_and_zero_tail():
    codes = torch.tensor([[0, 15, 7, 8]], dtype=torch.uint8)
    packed = codec.pack_codes(codes)
    assert packed.dtype == torch.uint8
    assert packed.tolist() == [[0xF0, 0x87]]

    odd = torch.tensor([[1, 2, 3]], dtype=torch.uint8)
    packed_odd = codec.pack_codes(odd)
    assert packed_odd.tolist() == [[0x21, 0x03]]
    # High nibble of the tail byte must be zero.
    assert int(packed_odd[0, 1]) >> 4 == 0
    unpacked = codec.unpack_codes(packed_odd, in_features=3)
    assert unpacked.tolist() == [[1, 2, 3]]

    bad_tail = packed_odd.clone()
    bad_tail[0, 1] = 0x13
    with pytest.raises(ValueError, match="padding|tail"):
        codec.unpack_codes(bad_tail, in_features=3)


def test_round_nearest_even_boundaries():
    values = torch.tensor(
        [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 0.499999, 0.500001],
        dtype=torch.float32,
    )
    got = codec.round_nearest_even(values)
    expected = torch.tensor(
        [-4.0, -2.0, -2.0, 0.0, 0.0, 2.0, 2.0, 4.0, 0.0, 1.0],
        dtype=torch.float32,
    )
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "row, expected_codes, expected_zero",
    [
        # all zero
        ([0.0, 0.0, 0.0, 0.0], [0, 0, 0, 0], 0),
        # one-sided positive
        ([0.5, 1.0, 2.0, 0.0], None, None),
        # constant positive: the zero-inclusive grid reaches the clipped endpoint
        ([1.0, 1.0, 1.0, 1.0], [15, 15, 15, 15], 0),
        # saturation at both clamp endpoints
        ([-100.0, 0.0, 100.0, 0.0], None, None),
    ],
)
def test_activation_quant_boundary_rows(row, expected_codes, expected_zero):
    x = torch.tensor([row], dtype=torch.float32)
    codes, delta, zero = codec.quantize_activation(x, clip_ratio=0.9)
    assert codes.shape == x.shape
    assert codes.dtype == torch.uint8
    assert delta.shape == (1,)
    assert delta.dtype == torch.float16
    assert zero.shape == (1,)
    assert zero.dtype == torch.int16
    assert int(codes.min()) >= 0 and int(codes.max()) <= 15
    if expected_codes is not None:
        assert codes.tolist() == [expected_codes]
    if expected_zero is not None:
        assert int(zero[0]) == expected_zero
    decoded = codec.dequantize_activation(codes, delta, zero)
    assert decoded.dtype == torch.float32
    assert torch.isfinite(decoded).all()


def test_activation_quant_all_zero_and_constant_behavior():
    zeros = torch.zeros(2, 8)
    codes, delta, zero = codec.quantize_activation(zeros)
    assert codes.tolist() == [[0] * 8, [0] * 8]
    assert zero.tolist() == [0, 0]
    torch.testing.assert_close(
        codec.dequantize_activation(codes, delta, zero),
        zeros,
        rtol=0,
        atol=0,
    )

    constants = torch.tensor([[1.0] * 8, [-1.0] * 8], dtype=torch.float32)
    codes, delta, zero = codec.quantize_activation(constants)
    decoded = codec.dequantize_activation(codes, delta, zero)
    assert torch.isfinite(decoded).all()
    assert zero.tolist() == [0, 15]
    assert codes.tolist() == [[15] * 8, [0] * 8]
    torch.testing.assert_close(decoded, constants * 0.9, atol=5e-4, rtol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_one_sided_zero_point_overflow_refits_only_affected_rows(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm required")
    x = torch.tensor([[10.0, 10.01], [-10.0, -10.01], [10.0, 20.0], [-7.0, 8.0]], device=device)
    codes, delta, zero = codec.quantize_activation(x, clip_ratio=1.0)
    assert codes.tolist() == [[15, 15], [0, 0], [0, 15], [0, 15]]
    assert zero.tolist() == [0, 15, -15, 7]
    expected = torch.tensor([[10.01, 10.01], [-10.01, -10.01], [10.0, 20.0], [-7.0, 8.0]], device=device)
    torch.testing.assert_close(codec.dequantize_activation(codes, delta, zero), expected, atol=0.01, rtol=0)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_values_rejected(bad):
    x = torch.zeros(1, 4, dtype=torch.float32)
    x[0, 1] = bad
    with pytest.raises(ValueError, match="finite"):
        codec.quantize_activation(x)
    weight = torch.zeros(2, 4, dtype=torch.float32)
    weight[0, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        codec.encode_weight(weight)


def test_weight_encode_decode_roundtrip_and_validation():
    torch.manual_seed(0)
    weight = torch.randn(7, 9, dtype=torch.float32)
    codes, delta, zero = codec.encode_weight(weight, clip_ratio=0.8)
    assert codes.shape == (7, 5)
    assert codes.dtype == torch.uint8
    assert delta.shape == (7,) and delta.dtype == torch.float16
    assert zero.shape == (7,) and zero.dtype == torch.int16
    decoded = codec.decode_weight(codes, delta, zero, in_features=9)
    assert decoded.shape == weight.shape and decoded.dtype == torch.float32
    assert torch.isfinite(decoded).all()
    # Every decoded row lies in the documented scaled range.
    for row in range(7):
        lo = float(decoded[row].min())
        hi = float(decoded[row].max())
        assert lo <= hi

    bad = codes.clone()
    bad[0, -1] |= 0xF0  # nonzero tail high nibble for odd in_features
    with pytest.raises(ValueError, match="padding|tail"):
        codec.decode_weight(bad, delta, zero, in_features=9)
    with pytest.raises(ValueError):
        codec.decode_weight(codes, delta.float(), zero, in_features=9)
    with pytest.raises(ValueError):
        codec.decode_weight(codes, delta, zero.long(), in_features=9)
    with pytest.raises(ValueError):
        codec.decode_weight(codes, delta, zero, in_features=8)


def test_delta_rounds_to_fp16_before_zero_point():
    # FP32 scale is slightly above 1/15. FP16 storage rounds below 1/15,
    # moving the interior value from just below to just above a half step.
    x = torch.tensor([[0.0, 0.3, 1.0]], dtype=torch.float32)
    codes, delta, zero = codec.quantize_activation(x, clip_ratio=1.0)
    assert delta.dtype == torch.float16
    assert float(delta[0]) == struct.unpack("<e", _fp16_bytes(1 / 15))[0]
    assert zero.tolist() == [0]
    assert codes.tolist() == [[0, 5, 15]]


def test_payload_bytes_and_bpw_match_spec():
    # 4096 x 4096, B=128, full path.
    shared = codec.payload_bytes(4096, 4096, 128, rotation=True, permutation=True, shared_rotation=True)
    independent = codec.payload_bytes(4096, 4096, 128, rotation=True, permutation=True, shared_rotation=False)
    assert shared == 8495104
    assert independent == 10526720
    assert codec.stored_bpw(4096, 4096, 128, rotation=True, permutation=True, shared_rotation=True) == pytest.approx(
        4.05078125
    )
    assert codec.stored_bpw(4096, 4096, 128, rotation=True, permutation=True, shared_rotation=False) == pytest.approx(
        5.01953125
    )
    # Bias is an extra FP32 row.
    assert (
        codec.payload_bytes(
            4096,
            4096,
            128,
            rotation=True,
            permutation=True,
            shared_rotation=True,
            include_bias=True,
        )
        == shared + 4096 * 4
    )
    # Rotation-only and transform-free paths.
    assert (
        codec.payload_bytes(4096, 4096, 128, rotation=True, permutation=False, shared_rotation=True)
        == 4096 * 2048 + 4 * 4096 + 6 * 4096 + 2 * 128 * 128
    )
    assert (
        codec.payload_bytes(4096, 4096, 128, rotation=False, permutation=False, shared_rotation=True)
        == 4096 * 2048 + 4 * 4096 + 6 * 4096
    )


def test_block_size_validation():
    codec.validate_block_size(128, in_features=256)
    with pytest.raises((ValueError, TypeError)):
        codec.validate_block_size(0, in_features=256)
    with pytest.raises((ValueError, TypeError)):
        codec.validate_block_size(128, in_features=250)
    with pytest.raises((ValueError, TypeError)):
        codec.validate_block_size(True, in_features=256)
    # Transform-free paths do not use block rotations, so block divisibility
    # is only enforced when rotations are actually requested.
    assert codec.rotation_shape(250, 128, rotation=False, permutation=False) == (0, 1, 128, 128)
    assert codec.payload_bytes(16, 250, 128, rotation=False, permutation=False) == (
        16 * 125 + 4 * 16 + 6 * 250
    )
    with pytest.raises(ValueError, match="divide"):
        codec.rotation_shape(250, 128, rotation=True, permutation=False)
    with pytest.raises(ValueError, match="divide"):
        codec.payload_bytes(16, 250, 128, rotation=True, permutation=False)


def test_chunked_encode_and_decode_match_full_reference_bitwise(monkeypatch):
    torch.manual_seed(17)
    weight = torch.randn(7, 9, dtype=torch.float32)
    original_chunk = getattr(codec, "_CHUNK_VALUES", None)
    try:
        monkeypatch.setattr(codec, "_CHUNK_VALUES", 1 << 20, raising=False)
        full_codes, full_delta, full_zero = codec.quantize_affine(weight, 0.8)
        full_packed = codec.pack_codes(full_codes)
        full_decoded = codec.decode_weight(full_packed, full_delta, full_zero, in_features=9)

        monkeypatch.setattr(codec, "_CHUNK_VALUES", 4, raising=False)
        packed, delta, zero = codec.encode_weight(weight, 0.8)
        decoded = codec.decode_weight(packed, delta, zero, in_features=9)
    finally:
        if original_chunk is not None:
            monkeypatch.setattr(codec, "_CHUNK_VALUES", original_chunk, raising=False)

    assert torch.equal(packed, full_packed)
    assert torch.equal(delta, full_delta)
    assert torch.equal(zero, full_zero)
    assert torch.equal(decoded, full_decoded)

    bad_delta = delta.clone().float()
    with pytest.raises(ValueError):
        codec.decode_weight(packed, bad_delta, zero, in_features=9)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
def test_affine_live_tensor_preserves_scale_gradient(device):
    x = torch.tensor([[-1., 0., 2.]], device=device, requires_grad=True)
    codes, delta, zero = codec.quantize_activation(x, 1.0)
    torch.testing.assert_close(codes, torch.tensor([[0, 5, 15]], dtype=torch.uint8, device=device))
    assert zero.item() == 5
    delta.sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([[-1., 0., 1.]], device=device) / 15)
