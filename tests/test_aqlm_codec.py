# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AQLM packed layout and explicit decoder contract tests."""

import math
from enum import IntEnum

import pytest
import torch

from gptqmodel.quantization.aqlm_codec import (
    AQLM_CODE_LAYOUT_SIGNED,
    AQLMQuantResult,
    aqlm_stored_bits_per_weight,
    code_container_dtype,
    codebook_bits_for_size,
    codebook_size_for_bits,
    decode_aqlm_weight,
    pack_codebook_indices,
    unpack_codebook_indices,
    validate_aqlm_shapes,
    validate_code_layout,
)


@pytest.mark.parametrize("bits", (8, 12, 16))
def test_pack_unpack_roundtrip_includes_boundaries(bits):
    size = 1 << bits
    assert codebook_size_for_bits(bits) == size
    half = size >> 1
    indices = torch.tensor(
        [[0, 1, half - 1, half, size - 2, size - 1], [half, 0, size - 1, 7, 42, 1]],
        dtype=torch.int64,
    )
    packed = pack_codebook_indices(indices, bits)
    assert packed.dtype == code_container_dtype(bits)
    assert packed.dtype == (torch.int8 if bits <= 8 else torch.int16)
    assert int(packed[0, 0]) == 0
    assert int(packed[0, 1]) == 1
    assert int(packed[0, 2]) == half - 1
    assert int(packed[0, 3]) == -half
    assert int(packed[0, 4]) == -2
    assert int(packed[0, 5]) == -1
    recovered = unpack_codebook_indices(packed, bits)
    assert recovered.dtype == torch.int64
    assert torch.equal(recovered, indices)


def test_pack_rejects_wrong_bits_and_out_of_range_values():
    with pytest.raises(ValueError, match="codebook bits"):
        pack_codebook_indices(torch.zeros(1, dtype=torch.int64), 7)
    with pytest.raises(ValueError, match=r"\[0, 255\]"):
        pack_codebook_indices(torch.tensor([256], dtype=torch.int64), 8)
    with pytest.raises(ValueError, match=r"\[0, 255\]"):
        pack_codebook_indices(torch.tensor([-1], dtype=torch.int64), 8)
    with pytest.raises(TypeError, match="integer tensor"):
        pack_codebook_indices(torch.tensor([1.0]), 8)


def test_unpack_requires_matching_container_dtype():
    with pytest.raises(TypeError, match="int8"):
        unpack_codebook_indices(torch.zeros(2, dtype=torch.int16), 8)
    with pytest.raises(TypeError, match="int16"):
        unpack_codebook_indices(torch.zeros(2, dtype=torch.int8), 12)


def _manual_decode(codebooks, codes, scales):
    num_codebooks, _, _, in_group_size = codebooks.shape
    out_features, num_groups, _ = codes.shape
    in_features = num_groups * in_group_size
    result = torch.zeros((out_features, in_features), dtype=torch.float64)
    unsigned = unpack_codebook_indices(codes, codebook_bits_for_size(codebooks.shape[1]))
    for out_index in range(out_features):
        for group_index in range(num_groups):
            start = group_index * in_group_size
            stop = start + in_group_size
            vector = torch.zeros(in_group_size, dtype=torch.float64)
            for codebook_index in range(num_codebooks):
                code = int(unsigned[out_index, group_index, codebook_index])
                vector += codebooks[codebook_index, code].reshape(-1).to(torch.float64)
            result[out_index, start:stop] = vector * float(scales[out_index, 0, 0, 0])
    return result


@pytest.mark.parametrize("bits", (8, 12))
def test_decode_matches_independent_scalar_oracle(bits):
    codebook_size = 1 << bits
    num_codebooks, out_features, in_features, in_group_size = 2, 3, 4, 2
    num_groups = in_features // in_group_size
    generator = torch.Generator().manual_seed(19)
    codebooks = torch.randn(
        (num_codebooks, codebook_size, 1, in_group_size),
        generator=generator,
        dtype=torch.float64,
    )
    # Use only a handful of entries so the manual scalar oracle stays small.
    raw = torch.randint(
        0,
        min(codebook_size, 5),
        (out_features, num_groups, num_codebooks),
        generator=generator,
    )
    codes = pack_codebook_indices(raw, bits)
    scales = torch.rand((out_features, 1, 1, 1), generator=generator, dtype=torch.float64) + 0.25
    decoded = decode_aqlm_weight(codebooks, codes, scales, out_dtype=torch.float64, tile_rows=None)
    expected = _manual_decode(codebooks, codes, scales)
    torch.testing.assert_close(decoded, expected, atol=1e-12, rtol=1e-12)


def test_tiled_decode_is_bitwise_equal_to_full_decode():
    bits = 8
    codebook_size = 1 << bits
    generator = torch.Generator().manual_seed(23)
    codebooks = torch.randn((2, codebook_size, 1, 3), generator=generator)
    raw = torch.randint(0, 8, (7, 2, 2), generator=generator)
    codes = pack_codebook_indices(raw, bits)
    scales = torch.rand((7, 1, 1, 1), generator=generator) + 0.5
    full = decode_aqlm_weight(codebooks, codes, scales, out_dtype=torch.float32, tile_rows=None)
    tiled = decode_aqlm_weight(codebooks, codes, scales, out_dtype=torch.float32, tile_rows=2)
    assert torch.equal(full, tiled)
    assert full.shape == (7, 6)


def test_stored_bpw_counts_codebooks_indices_and_scales_once():
    codebooks = torch.zeros((2, 256, 1, 8), dtype=torch.float32)
    codes = torch.zeros((4, 2, 2), dtype=torch.int8)
    scales = torch.ones((4, 1, 1, 1), dtype=torch.float32)
    expected_bytes = (
        codebooks.numel() * codebooks.element_size()
        + codes.numel() * codes.element_size()
        + scales.numel() * scales.element_size()
    )
    source_weights = 4 * (2 * 8)
    assert math.isclose(
        aqlm_stored_bits_per_weight(codebooks, codes, scales),
        8.0 * expected_bytes / source_weights,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_validate_shapes_rejects_bad_geometry_and_containers():
    codebooks = torch.zeros((2, 256, 1, 4), dtype=torch.float32)
    codes = torch.zeros((3, 2, 2), dtype=torch.int8)
    scales = torch.ones((3, 1, 1, 1), dtype=torch.float32)
    dims = validate_aqlm_shapes(codebooks, codes, scales, in_features=8, out_features=3)
    assert dims == (2, 256, 4, 2, 3, 8)

    with pytest.raises(ValueError, match="unit third axis"):
        validate_aqlm_shapes(torch.zeros((2, 256, 2, 4)), codes, scales)
    with pytest.raises(ValueError, match="codes cover"):
        validate_aqlm_shapes(codebooks, codes, scales, in_features=9)
    with pytest.raises(ValueError, match="scales"):
        validate_aqlm_shapes(codebooks, codes, torch.ones((3, 1, 1), dtype=torch.float32))
    with pytest.raises(TypeError, match="codes must use"):
        validate_aqlm_shapes(codebooks, torch.zeros((3, 2, 2), dtype=torch.int16), scales)
    with pytest.raises(ValueError, match="power of two"):
        validate_aqlm_shapes(
            torch.zeros((1, 250, 1, 2)),
            torch.zeros((1, 1, 1), dtype=torch.int8),
            torch.ones((1, 1, 1, 1)),
        )


def test_decode_empty_output_rows_and_quant_result_fields():
    codebooks = torch.zeros((1, 256, 1, 2), dtype=torch.float32)
    codes = torch.empty((0, 1, 1), dtype=torch.int8)
    scales = torch.empty((0, 1, 1, 1), dtype=torch.float32)
    decoded = decode_aqlm_weight(codebooks, codes, scales, out_dtype=torch.float32)
    assert tuple(decoded.shape) == (0, 2)
    result = AQLMQuantResult(
        codebooks=codebooks,
        codes=codes,
        scales=scales,
        stats={"bits": 8},
    )
    assert result.quantized_weight is None
    assert result.stats["bits"] == 8


PAIRED12_LAYOUT = "paired12-v1"


def test_paired12_layout_byte_order_and_boundaries_in_both_positions():
    # codebook 0 occupies the low 12 bits and codebook 1 the high 12 bits of
    # the little-endian 24-bit group value.
    boundary = torch.tensor(
        [
            [0, 0],
            [2047, 0],
            [0, 2047],
            [2048, 0],
            [0, 2048],
            [4095, 4095],
            [4095, 0],
            [0, 4095],
            [2748, 3567],  # 0xABC, 0xDEF
        ],
        dtype=torch.int64,
    )
    packed = pack_codebook_indices(boundary, 12, layout_version=PAIRED12_LAYOUT)
    assert code_container_dtype(12, layout_version=PAIRED12_LAYOUT) is torch.uint8
    assert code_container_dtype(12) is torch.int16
    assert packed.dtype is torch.uint8
    assert packed.shape == (9, 3)
    assert torch.equal(
        packed[8],
        torch.tensor([0xBC, 0xFA, 0xDE], dtype=torch.uint8),
    )
    unpacked = unpack_codebook_indices(packed, 12, layout_version=PAIRED12_LAYOUT)
    assert unpacked.dtype is torch.int64
    assert unpacked.shape == (9, 2)
    assert torch.equal(unpacked, boundary)


def test_paired12_packing_reduces_4096_indices_from_8192_to_6144_bytes():
    indices = torch.arange(4096, dtype=torch.int64).reshape(-1, 2)
    signed = pack_codebook_indices(indices, 12)
    paired = pack_codebook_indices(indices, 12, layout_version=PAIRED12_LAYOUT)
    assert signed.nbytes == 8192
    assert paired.nbytes == 6144
    assert torch.equal(
        unpack_codebook_indices(signed, 12),
        unpack_codebook_indices(paired, 12, layout_version=PAIRED12_LAYOUT),
    )


def test_paired12_rejects_malformed_lengths_dtypes_and_recipes():
    with pytest.raises(ValueError, match="last dimension"):
        pack_codebook_indices(torch.zeros((4, 3), dtype=torch.int64), 12, layout_version=PAIRED12_LAYOUT)
    with pytest.raises(ValueError, match="last dimension"):
        pack_codebook_indices(torch.zeros((4,), dtype=torch.int64), 12, layout_version=PAIRED12_LAYOUT)
    with pytest.raises(ValueError, match=r"\[0, 4095\]"):
        pack_codebook_indices(
            torch.tensor([[0, 4096]], dtype=torch.int64), 12, layout_version=PAIRED12_LAYOUT
        )
    with pytest.raises(ValueError, match="last dimension"):
        unpack_codebook_indices(
            torch.zeros((4, 2), dtype=torch.uint8), 12, layout_version=PAIRED12_LAYOUT
        )
    with pytest.raises(TypeError, match="uint8"):
        unpack_codebook_indices(
            torch.zeros((4, 3), dtype=torch.int8), 12, layout_version=PAIRED12_LAYOUT
        )
    for bits in (8, 16):
        with pytest.raises(ValueError, match="paired12"):
            pack_codebook_indices(
                torch.zeros((4, 2), dtype=torch.int64), bits, layout_version=PAIRED12_LAYOUT
            )
        with pytest.raises(ValueError, match="paired12"):
            unpack_codebook_indices(
                torch.zeros((4, 3), dtype=torch.uint8), bits, layout_version=PAIRED12_LAYOUT
            )
    with pytest.raises(ValueError, match="layout"):
        pack_codebook_indices(torch.zeros((4, 2), dtype=torch.int64), 12, layout_version="unknown")


def test_paired12_empty_input_roundtrips():
    empty = torch.empty((0, 2), dtype=torch.int64)
    packed = pack_codebook_indices(empty, 12, layout_version=PAIRED12_LAYOUT)
    assert packed.shape == (0, 3)
    assert packed.dtype is torch.uint8
    unpacked = unpack_codebook_indices(packed, 12, layout_version=PAIRED12_LAYOUT)
    assert unpacked.shape == (0, 2)
    assert unpacked.dtype is torch.int64


def test_paired12_decode_matches_independent_scalar_oracle_and_tiles():
    bits = 12
    codebook_size = 1 << bits
    num_codebooks, out_features, in_features, in_group_size = 2, 3, 4, 2
    num_groups = in_features // in_group_size
    generator = torch.Generator().manual_seed(31)
    codebooks = torch.randn(
        (num_codebooks, codebook_size, 1, in_group_size),
        generator=generator,
        dtype=torch.float64,
    )
    raw = torch.tensor(
        [[[0, 4095], [2047, 2048]], [[4095, 0], [2048, 2047]], [[0, 0], [4095, 4095]]],
        dtype=torch.int64,
    )
    codes = pack_codebook_indices(raw, bits, layout_version=PAIRED12_LAYOUT)
    scales = torch.rand((out_features, 1, 1, 1), generator=generator, dtype=torch.float64) + 0.25
    decoded = decode_aqlm_weight(
        codebooks,
        codes,
        scales,
        out_dtype=torch.float64,
        layout_version=PAIRED12_LAYOUT,
    )
    expected = torch.zeros((out_features, in_features), dtype=torch.float64)
    for out_index in range(out_features):
        for group_index in range(num_groups):
            vector = torch.zeros(in_group_size, dtype=torch.float64)
            for codebook_index in range(num_codebooks):
                code = int(raw[out_index, group_index, codebook_index])
                vector += codebooks[codebook_index, code].reshape(-1)
            expected[out_index, group_index * in_group_size : (group_index + 1) * in_group_size] = (
                vector * scales[out_index, 0, 0, 0]
            )
    torch.testing.assert_close(decoded, expected, atol=1e-12, rtol=1e-12)
    tiled = decode_aqlm_weight(
        codebooks,
        codes,
        scales,
        out_dtype=torch.float64,
        tile_rows=1,
        layout_version=PAIRED12_LAYOUT,
    )
    assert torch.equal(decoded, tiled)


def test_paired12_stored_bpw_counts_three_bytes_per_group_and_validates_geometry():
    codebooks = torch.zeros((2, 4096, 1, 8), dtype=torch.float32)
    codes = torch.zeros((4, 2, 3), dtype=torch.uint8)
    scales = torch.ones((4, 1, 1, 1), dtype=torch.float32)
    expected_bytes = (
        codebooks.numel() * codebooks.element_size()
        + codes.numel() * codes.element_size()
        + scales.numel() * scales.element_size()
    )
    source_weights = 4 * (2 * 8)
    assert math.isclose(
        aqlm_stored_bits_per_weight(codebooks, codes, scales, layout_version=PAIRED12_LAYOUT),
        8.0 * expected_bytes / source_weights,
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    dims = validate_aqlm_shapes(
        codebooks, codes, scales, in_features=16, out_features=4, layout_version=PAIRED12_LAYOUT
    )
    assert dims == (2, 4096, 8, 2, 4, 12)
    with pytest.raises(TypeError, match="codes must use torch.uint8"):
        validate_aqlm_shapes(
            codebooks,
            torch.zeros((4, 2, 3), dtype=torch.int16),
            scales,
            layout_version=PAIRED12_LAYOUT,
        )
    with pytest.raises(ValueError, match="paired12"):
        validate_aqlm_shapes(
            torch.zeros((1, 4096, 1, 8), dtype=torch.float32),
            codes,
            scales,
            layout_version=PAIRED12_LAYOUT,
        )


def test_signed_layout_explicitly_matches_default_8_16_bit_paths():
    for bits in (8, 16):
        indices = torch.tensor([[0, 1, (1 << bits) - 1, (1 << (bits - 1))]], dtype=torch.int64)
        default = pack_codebook_indices(indices, bits)
        explicit = pack_codebook_indices(indices, bits, layout_version="signed")
        assert torch.equal(default, explicit)
        assert torch.equal(
            unpack_codebook_indices(default, bits),
            unpack_codebook_indices(explicit, bits, layout_version="signed"),
        )


class _CodebookWidth(IntEnum):
    SIGNED = 8
    PAIRED = 12


@pytest.mark.parametrize("bad_bits", (8.9, 8.0, True, False, "8", 7, None, _CodebookWidth.SIGNED))
def test_codebook_size_for_bits_rejects_invalid_bits(bad_bits):
    with pytest.raises(ValueError, match="codebook bits"):
        codebook_size_for_bits(bad_bits)


@pytest.fixture(params=((AQLM_CODE_LAYOUT_SIGNED, 8), (PAIRED12_LAYOUT, 12)), ids=("signed", "paired12"))
def layout_and_bits(request):
    return request.param


@pytest.fixture(params=("fractional", "float", "string", "enum", "true", "false", "unsupported", "none"))
def invalid_bits(request, layout_and_bits):
    _, bits = layout_and_bits
    return {
        "fractional": bits + 0.9,
        "float": float(bits),
        "string": str(bits),
        "enum": _CodebookWidth(bits),
        "true": True,
        "false": False,
        "unsupported": 7,
        "none": None,
    }[request.param]


def test_validate_code_layout_checks_bits_when_supplied(layout_and_bits):
    layout, bits = layout_and_bits
    assert validate_code_layout(layout) == layout
    assert validate_code_layout(layout, bits=bits) == layout
    with pytest.raises(ValueError, match="codebook bits"):
        validate_code_layout(layout, bits=float(bits))


def test_code_container_dtype_rejects_invalid_bits(layout_and_bits, invalid_bits):
    layout, _ = layout_and_bits
    with pytest.raises(ValueError, match="codebook bits"):
        code_container_dtype(invalid_bits, layout_version=layout)


def test_pack_codebook_indices_rejects_invalid_bits_before_packing(layout_and_bits, invalid_bits):
    layout, _ = layout_and_bits
    with pytest.raises(ValueError, match="codebook bits"):
        pack_codebook_indices(torch.zeros((1, 2), dtype=torch.int64), invalid_bits, layout_version=layout)
    with pytest.raises(ValueError, match="codebook bits"):
        pack_codebook_indices(object(), invalid_bits, layout_version=layout)


def test_unpack_codebook_indices_rejects_invalid_bits_before_decoding(layout_and_bits, invalid_bits):
    layout, _ = layout_and_bits
    codes = torch.zeros((1, 3), dtype=torch.uint8) if layout == PAIRED12_LAYOUT else torch.zeros(1, dtype=torch.int8)
    with pytest.raises(ValueError, match="codebook bits"):
        unpack_codebook_indices(codes, invalid_bits, layout_version=layout)
    with pytest.raises(ValueError, match="codebook bits"):
        unpack_codebook_indices(object(), invalid_bits, layout_version=layout)
