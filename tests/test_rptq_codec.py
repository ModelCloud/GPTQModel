# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""RPTQ packed codec and affine-parameter tests against scalar oracles."""

from __future__ import annotations

import pytest
import torch

from gptqmodel.quantization import rptq_codec as codec


def _oracle_pack(row, bits):
    out = bytearray((len(row) * bits + 7) // 8)
    offset = 1 << (bits - 1)
    for index, signed in enumerate(row):
        unsigned = signed + offset
        assert 0 <= unsigned < (1 << bits)
        for bit in range(bits):
            position = index * bits + bit
            if (unsigned >> bit) & 1:
                out[position // 8] |= 1 << (position % 8)
    return list(out)


def _oracle_unpack(packed, columns, bits):
    signed = []
    offset = 1 << (bits - 1)
    for index in range(columns):
        value = 0
        for bit in range(bits):
            position = index * bits + bit
            value |= ((packed[position // 8] >> (position % 8)) & 1) << bit
        signed.append(value - offset)
    return signed


@pytest.mark.parametrize("bits", codec.SUPPORTED_BITS)
def test_pack_unpack_matches_independent_bit_oracle(bits):
    lo = -(1 << (bits - 1))
    hi = (1 << (bits - 1)) - 1
    for columns in (1, 2, 3, 5, 8, 9, 17):
        codes = torch.randint(lo, hi + 1, (3, columns), dtype=torch.int32)
        packed = codec.pack_codes(codes, bits)
        assert packed.dtype == torch.uint8
        assert packed.shape == (3, codec.packed_bytes(columns, bits))
        for row in range(3):
            assert packed[row].tolist() == _oracle_pack(codes[row].tolist(), bits)
        unpacked = codec.unpack_codes(packed, 3, columns, bits)
        assert torch.equal(unpacked, codes)
        for row in range(3):
            assert unpacked[row].tolist() == _oracle_unpack(
                packed[row].tolist(), columns, bits
            )


def test_four_bit_golden_bytes():
    codes = torch.tensor([[-8, -1, 0, 7]], dtype=torch.int32)
    packed = codec.pack_codes(codes, 4)
    assert packed.tolist() == [[0x70, 0xF8]]


def test_odd_width_high_nibble_is_zero_and_padding_rejected():
    codes = torch.tensor([[-8, -1, 0]], dtype=torch.int32)
    packed = codec.pack_codes(codes, 4)
    assert packed.shape == (1, 2)
    assert packed[0, 1].item() == 0x08  # third code is 0 -> unsigned 8
    padded = packed.clone()
    padded[0, 1] = padded[0, 1] | 0xF0
    with pytest.raises(ValueError, match="padding"):
        codec.unpack_codes(padded, 1, 3, 4)
    assert torch.equal(codec.unpack_codes(padded, 1, 3, 4, check_padding=False), codes)


def test_invalid_code_range_and_shape_rejected():
    with pytest.raises(ValueError):
        codec.pack_codes(torch.tensor([[-9]], dtype=torch.int32), 4)
    with pytest.raises(ValueError):
        codec.pack_codes(torch.tensor([[8]], dtype=torch.int32), 4)
    with pytest.raises(ValueError):
        codec.unpack_codes(torch.zeros((2, 1), dtype=torch.uint8), 1, 4, 4)


def test_fit_affine_matches_paper_formula_and_rounds_half_even():
    low = torch.tensor([-1.0, 0.0, 5.0, 1000.0])
    high = torch.tensor([1.0, 0.0, 5.0, 1000.0001])
    scale, zero = codec.fit_affine_params(low, high, 4)
    assert scale.dtype == torch.float16
    assert zero.dtype == torch.int16
    # [-1, 1] -> s=0.125, z=0; zero constant -> s=1e-4, z=0.
    assert float(scale[0]) == pytest.approx(0.125)
    assert int(zero[0]) == 0
    assert float(scale[1]) == pytest.approx(1e-4, rel=1e-2)
    assert int(zero[1]) == 0
    # constant non-zero uses a safe scale with an in-range zero point.
    assert abs(int(zero[2])) <= 8
    decoded = codec.dequantize_affine(
        torch.zeros(1, dtype=torch.int32), scale[2:3], zero[2:3]
    )
    assert decoded.item() == pytest.approx(5.0, abs=0.01)
    # near-constant large value must not clamp its zero point and lose offset.
    assert abs(int(zero[3])) <= codec.ZERO_BUDGET
    decoded = codec.dequantize_affine(
        torch.tensor([0], dtype=torch.int32), scale[3:4], zero[3:4]
    )
    assert decoded.item() == pytest.approx(1000.0, abs=0.25)


def test_fit_affine_activation_16_is_identity():
    scale, zero = codec.fit_affine_params(
        torch.tensor([-2.0]), torch.tensor([3.0]), 16, activation=True
    )
    assert float(scale[0]) == 1.0
    assert int(zero[0]) == 0
    with pytest.raises(ValueError, match="finite"):
        codec.fit_affine_params(
            torch.tensor([float("nan")]), torch.tensor([3.0]), 16, activation=True
        )


def test_fit_affine_constant_negative_and_unrepresentable_offset():
    scale, zero = codec.fit_affine_params(
        torch.tensor([-5.0]), torch.tensor([-5.0]), 4
    )
    decoded = codec.dequantize_affine(
        torch.zeros(1, dtype=torch.int32), scale, zero
    )
    assert decoded.item() == pytest.approx(-5.0, abs=0.01)

    with pytest.raises(ValueError, match="INT16"):
        codec.fit_affine_params(
            torch.tensor([1e9]), torch.tensor([1e9 + 1.0]), 4
        )


def test_quantize_dequantize_rounding_endpoints_and_zero_outside_code_range():
    # Round-half-even: 0.5 -> 0, 1.5 -> 2, -0.5 -> 0, -1.5 -> -2.
    values = torch.tensor([0.5, 1.5, -0.5, -1.5])
    codes = codec.quantize_affine(
        values, torch.tensor([1.0]), torch.tensor([0], dtype=torch.int16), 4
    )
    assert codes.tolist() == [0, 2, 0, -2]
    # Clamp to [-8, 7].
    codes = codec.quantize_affine(
        torch.tensor([100.0, -100.0]),
        torch.tensor([1.0]),
        torch.tensor([0], dtype=torch.int16),
        4,
    )
    assert codes.tolist() == [7, -8]
    # All-positive cluster has a zero point below the code range; code 0
    # still decodes near the cluster minimum.
    low = torch.tensor([100.0])
    high = torch.tensor([101.0])
    scale, zero = codec.fit_affine_params(low, high, 4)
    assert int(zero[0]) < -8
    codes = codec.quantize_affine(
        torch.tensor([100.0, 101.0]), scale, zero, 4
    )
    decoded = codec.dequantize_affine(codes, scale, zero)
    assert decoded[0].item() == pytest.approx(100.0, abs=0.125)
    assert decoded[1].item() == pytest.approx(101.0, abs=0.125)


def test_non_finite_and_inverted_bounds_rejected():
    with pytest.raises(ValueError):
        codec.fit_affine_params(
            torch.tensor([float("nan")]), torch.tensor([1.0]), 4
        )
    with pytest.raises(ValueError):
        codec.fit_affine_params(torch.tensor([2.0]), torch.tensor([1.0]), 4)
    with pytest.raises(ValueError):
        codec.quantize_affine(
            torch.tensor([float("inf")]),
            torch.tensor([1.0]),
            torch.tensor([0], dtype=torch.int16),
            4,
        )


def test_activation_fake_quant_and_16_bit_identity():
    values = torch.tensor([[0.5, 1.0, 2.0, -1.5]], dtype=torch.float32)
    bounds = torch.tensor([0, 2, 4], dtype=torch.int32)
    act_scales = torch.tensor([0.5, 0.5], dtype=torch.float16)
    act_zeros = torch.tensor([0, 0], dtype=torch.int16)
    quantized = codec.quantize_dequantize_activations(
        values, act_scales, act_zeros, bounds, 4
    )
    expected = torch.tensor([[0.5, 1.0, 2.0, -1.5]], dtype=torch.float32)
    torch.testing.assert_close(quantized, expected, rtol=0, atol=0)
    identity = codec.quantize_dequantize_activations(
        values, act_scales, act_zeros, bounds, 16
    )
    assert identity is values


def test_dynamic_activation_fake_quant_constant_and_boundaries():
    values = torch.tensor(
        [[0.5, 1.0, 2.0, -1.5], [3.0, 3.0, 3.0, 3.0]],
        dtype=torch.float32,
    )
    bounds = torch.tensor([0, 2, 4], dtype=torch.int32)
    out = codec.quantize_dequantize_activations_dynamic(values, bounds, 4)
    assert out.dtype == torch.float32
    # Row 0 clusters are independent dynamic grids; row 1 is constant per
    # cluster and must decode back to its exact value.
    torch.testing.assert_close(out[1], values[1], rtol=0, atol=0.01)
    assert not torch.equal(out[0], values[0])
    identity = codec.quantize_dequantize_activations_dynamic(values, bounds, 16)
    assert identity is values
    with pytest.raises(ValueError, match="strictly increasing"):
        codec.quantize_dequantize_activations_dynamic(
            values, torch.tensor([0, 2, 2, 4], dtype=torch.int32), 4
        )
    with pytest.raises(ValueError, match="finite"):
        codec.quantize_dequantize_activations_dynamic(
            torch.tensor([[float("nan"), 1.0, 2.0, 3.0]]),
            bounds,
            4,
        )


def test_payload_and_stored_bpw_accounting():
    payload = codec.payload_bytes(4096, 4096, 32, 4, activation_bits=4)
    assert payload == 8_388_608 + 524_288 + 128 + 16_384 + 132
    bpw = codec.stored_bpw(4096, 4096, 32, 4, activation_bits=4)
    assert bpw == pytest.approx(4.2578, abs=1e-3)
    with_bias = codec.payload_bytes(8, 16, 4, 4, bias=True)
    assert with_bias == codec.payload_bytes(8, 16, 4, 4, bias=False) + 8 * 4


def test_validate_tensors_rejects_bad_permutation_and_bounds():
    rows, columns, clusters, bits = 2, 4, 2, 4
    codes = codec.pack_codes(torch.zeros((rows, columns), dtype=torch.int32), bits)
    scales = torch.ones((rows, clusters), dtype=torch.float16)
    zeros = torch.zeros((rows, clusters), dtype=torch.int16)
    perm = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    bounds = torch.tensor([0, 2, 4], dtype=torch.int32)
    act_scales = torch.ones(clusters, dtype=torch.float16)
    act_zeros = torch.zeros(clusters, dtype=torch.int16)
    kwargs = {
        "in_features": columns,
        "out_features": rows,
        "clusters": clusters,
        "bits": bits,
        "activation_bits": 4,
    }
    codec.validate_rptq_tensors(
        codes, scales, zeros, perm, bounds, act_scales, act_zeros, **kwargs
    )
    with pytest.raises(ValueError, match="bijection"):
        codec.validate_rptq_tensors(
            codes,
            scales,
            zeros,
            torch.tensor([0, 0, 2, 3], dtype=torch.int32),
            bounds,
            act_scales,
            act_zeros,
            **kwargs,
        )
    with pytest.raises(ValueError, match="out of range"):
        codec.validate_rptq_tensors(
            codes,
            scales,
            zeros,
            torch.tensor([0, 1, 2, 4], dtype=torch.int32),
            bounds,
            act_scales,
            act_zeros,
            **kwargs,
        )
    with pytest.raises(ValueError, match="start at 0"):
        codec.validate_rptq_tensors(
            codes,
            scales,
            zeros,
            perm,
            torch.tensor([1, 2, 4], dtype=torch.int32),
            act_scales,
            act_zeros,
            **kwargs,
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        codec.validate_rptq_tensors(
            codes,
            scales,
            zeros,
            perm,
            torch.tensor([0, 4, 4], dtype=torch.int32),
            act_scales,
            act_zeros,
            **kwargs,
        )
    with pytest.raises(ValueError, match="finite and positive"):
        codec.validate_rptq_tensors(
            codes,
            scales,
            zeros,
            perm,
            bounds,
            -act_scales,
            act_zeros,
            **kwargs,
        )


def test_decode_weight_uses_non_self_inverse_permutation_and_cluster_grids():
    # new-to-old mapping p = [1, 2, 0, 3]: a non-self-inverse 3-cycle.
    perm = torch.tensor([1, 2, 0, 3], dtype=torch.int32)
    bounds = torch.tensor([0, 2, 4], dtype=torch.int32)
    bits, clusters = 4, 2
    rows, columns = 2, 4
    signed = torch.tensor(
        [[-8, 7, 0, 1], [2, -3, 7, -8]], dtype=torch.int32
    )
    packed = codec.pack_codes(signed, bits)
    scales = torch.tensor(
        [[0.25, 0.5], [0.125, 0.25]], dtype=torch.float16
    )
    zeros = torch.tensor([[0, 2], [1, -1]], dtype=torch.int16)
    decoded = codec.decode_weight(
        packed,
        scales,
        zeros,
        perm,
        bounds,
        in_features=columns,
        out_features=rows,
        clusters=clusters,
        bits=bits,
    )
    expected = torch.empty((rows, columns), dtype=torch.float32)
    cluster_of_permuted = [0, 0, 1, 1]
    for row in range(rows):
        for new_col in range(columns):
            old_col = int(perm[new_col])
            cluster = cluster_of_permuted[new_col]
            value = float(scales[row, cluster]) * (
                float(signed[row, new_col]) - float(zeros[row, cluster])
            )
            expected[row, old_col] = value
    torch.testing.assert_close(decoded, expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("bits,columns", [(2, 3), (3, 3), (4, 5), (8, 5)])
def test_checkpoint_validation_checks_padding_without_expanding_codes(monkeypatch, device, bits, columns):
    codes = codec.pack_codes(torch.zeros(2, columns, dtype=torch.int32), bits).to(device)
    args = (
        torch.ones(2, 1, dtype=torch.float16, device=device),
        torch.zeros(2, 1, dtype=torch.int16, device=device),
        torch.arange(columns, dtype=torch.int32, device=device),
        torch.tensor([0, columns], dtype=torch.int32, device=device),
        torch.ones(1, dtype=torch.float16, device=device),
        torch.zeros(1, dtype=torch.int16, device=device),
    )
    kwargs = {
        "in_features": columns, "out_features": 2, "clusters": 1,
        "bits": bits, "activation_bits": 4,
    }

    def unexpected_decode(*args, **kwargs):
        pytest.fail("Checkpoint validation must not unpack the projection")

    monkeypatch.setattr(codec, "unpack_codes", unexpected_decode)
    codec.validate_rptq_tensors(codes, *args, **kwargs)
    if columns * bits % 8:
        codes[-1, -1] |= 128
        with pytest.raises(ValueError, match="non-zero padding"):
            codec.validate_rptq_tensors(codes, *args, **kwargs)
        codec.validate_rptq_tensors(codes, *args, **kwargs, check_padding=False)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_dynamic_activation_grid_handles_large_finite_ranges(device):
    limit = torch.finfo(torch.float32).max
    values = torch.tensor([[-limit, limit], [limit, limit], [-limit, -0.4 * limit]], device=device)
    result = codec.quantize_dequantize_activations_dynamic(
        values, torch.tensor([0, 2], dtype=torch.int32), 4
    )
    # For the symmetric range the grid step is 2*limit/16 and the signed
    # endpoints are -8 and 7. The constant row uses its exact value.
    # The last row's lower code decodes to -1.0125 * limit before clamping.
    expected = torch.tensor([[-limit, limit * 7 / 8], [limit, limit], [-limit, -0.45 * limit]], device=device)
    torch.testing.assert_close(result, expected, rtol=1e-7, atol=0)
