# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""SqueezeLLM packed codec (squeezellm-v1) against independent byte/CSR oracles."""

import pytest
import torch

from gptqmodel.quantization import squeezellm_codec as codec


def _le_bytes(tensor: torch.Tensor) -> list[int]:
    """Extract little-endian bytes from an int32 tensor in row-major order."""

    unsigned = tensor.detach().cpu().to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(4, dtype=torch.int64) * 8
    return ((unsigned.unsqueeze(-1) >> shifts) & 0xFF).reshape(-1).tolist()


def _oracle_words(codes: torch.Tensor, bits: int) -> list[int]:
    """Independent Python big-int bitstream oracle for packed unsigned words."""

    out_features, in_features = codes.shape
    padded = codec.padded_in_features(in_features)
    words = codec.packed_words(in_features, bits)
    per_column = []
    for out in range(out_features):
        stream = 0
        for index in range(padded):
            value = int(codes[out, index].item()) if index < in_features else 0
            stream |= value << (index * bits)
        per_column.append([(stream >> (32 * word)) & 0xFFFFFFFF for word in range(words)])
    return [per_column[out][word] for word in range(words) for out in range(out_features)]


def _oracle_bytes(codes: torch.Tensor, bits: int) -> list[int]:
    result = []
    for word in _oracle_words(codes, bits):
        result.extend((word >> (8 * byte)) & 0xFF for byte in range(4))
    return result


def test_constants_and_geometry():
    assert codec.LAYOUT_ID == "squeezellm-v1"
    assert codec.SQUEEZELLM_LAYOUT_VERSION == codec.LAYOUT_ID
    assert codec.SUPPORTED_BITS == (3, 4)
    assert codec.SQUEEZELLM_BITS == codec.SUPPORTED_BITS
    assert codec.CODEBOOK_DTYPE == torch.float32
    assert codec.RESIDUAL_DTYPE == torch.float32
    assert codec.PACK_DTYPE == torch.int32

    for bits in (3, 4):
        assert codec.validate_bits(bits) == bits
    for bits in (True, 2, 5, 3.0, "3", None):
        with pytest.raises(ValueError):
            codec.validate_bits(bits)

    assert codec.padded_in_features(1) == 32
    assert codec.padded_in_features(31) == 32
    assert codec.padded_in_features(32) == 32
    assert codec.padded_in_features(33) == 64
    assert codec.padded_in_features(64) == 64
    assert codec.padded_in_features(65) == 96
    for bad in (0, -1, True, 32.0):
        with pytest.raises(ValueError):
            codec.padded_in_features(bad)

    assert codec.packed_words(31, 3) == 3
    assert codec.packed_words(31, 4) == 4
    assert codec.packed_words(32, 3) == 3
    assert codec.packed_words(32, 4) == 4
    assert codec.packed_words(33, 3) == 6
    assert codec.packed_words(33, 4) == 8
    with pytest.raises(ValueError):
        codec.packed_words(0, 3)
    with pytest.raises(ValueError):
        codec.packed_words(32, 2)


def test_pack_codes_known_3bit_bytes():
    codes = torch.tensor([[index % 8 for index in range(32)]], dtype=torch.int64)
    packed = codec.pack_codes(codes, 3)
    assert packed.shape == (3, 1)
    assert packed.dtype == torch.int32
    assert _le_bytes(packed) == [0x88, 0xC6, 0xFA] * 4

    unpacked = codec.unpack_codes(packed, 1, 32, 3)
    assert unpacked.dtype == torch.int64
    assert unpacked.shape == (1, 32)
    assert torch.equal(unpacked, codes)


def test_pack_codes_known_4bit_bytes():
    codes = torch.tensor([[index % 16 for index in range(32)]], dtype=torch.int64)
    packed = codec.pack_codes(codes, 4)
    assert packed.shape == (4, 1)
    assert packed.dtype == torch.int32
    assert _le_bytes(packed) == [
        0x10,
        0x32,
        0x54,
        0x76,
        0x98,
        0xBA,
        0xDC,
        0xFE,
        0x10,
        0x32,
        0x54,
        0x76,
        0x98,
        0xBA,
        0xDC,
        0xFE,
    ]

    unsigned = (packed.to(torch.int64) & 0xFFFFFFFF).flatten()
    assert unsigned.tolist() == [
        0x76543210,
        0xFEDCBA98,
        0x76543210,
        0xFEDCBA98,
    ]
    unpacked = codec.unpack_codes(packed, 1, 32, 4)
    assert unpacked.dtype == torch.int64
    assert torch.equal(unpacked, codes)


def test_three_bit_code_crosses_word_boundary():
    # Code 10 starts at bit 30 and spans bit 32 into the next word; code 11
    # begins at bit 33.
    codes = torch.zeros((1, 32), dtype=torch.int64)
    codes[0, 10] = 5  # 0b101 across bits 30, 31, 32
    codes[0, 11] = 3  # 0b011 at bits 33, 34, 35
    packed = codec.pack_codes(codes, 3)
    assert packed.shape == (3, 1)
    unsigned = packed.to(torch.int64) & 0xFFFFFFFF

    assert int((unsigned[0, 0] >> 30) & 0x3) == 0b01
    assert int(unsigned[1, 0] & 0x1) == 0b1
    assert int((unsigned[1, 0] >> 1) & 0x7) == 0b011

    assert _le_bytes(packed) == _oracle_bytes(codes, 3)
    assert torch.equal(codec.unpack_codes(packed, 1, 32, 3), codes)


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("in_features", [31, 33])
def test_padding_for_non_word_widths(bits, in_features):
    generator = torch.Generator().manual_seed(100 + bits * 10 + in_features)
    out_features = 3
    codes = torch.randint(
        0,
        1 << bits,
        (out_features, in_features),
        generator=generator,
        dtype=torch.int64,
    )
    padded = codec.padded_in_features(in_features)
    packed = codec.pack_codes(codes, bits)
    assert packed.dtype == torch.int32
    assert packed.shape == (
        codec.packed_words(in_features, bits),
        out_features,
    )

    unpacked = codec.unpack_codes(packed, out_features, in_features, bits)
    assert unpacked.shape == (out_features, in_features)
    assert unpacked.dtype == torch.int64
    assert torch.equal(unpacked, codes)

    # The same physical words contain the zero-filled padded tail codes.
    full = codec.unpack_codes(packed, out_features, padded, bits)
    assert full.shape == (out_features, padded)
    assert torch.equal(full[:, :in_features], codes)
    assert bool((full[:, in_features:] == 0).all())


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("in_features", [1, 7, 31, 32, 33, 63, 65])
def test_random_roundtrip_and_independent_bitstream_oracle(bits, in_features):
    generator = torch.Generator().manual_seed(1000 + bits * 100 + in_features)
    out_features = 3
    codes = torch.randint(
        0,
        1 << bits,
        (out_features, in_features),
        generator=generator,
        dtype=torch.int64,
    )
    packed = codec.pack_codes(codes, bits)
    assert packed.dtype == torch.int32
    assert packed.shape == (
        codec.packed_words(in_features, bits),
        out_features,
    )
    assert _le_bytes(packed) == _oracle_bytes(codes, bits)

    unpacked = codec.unpack_codes(packed, out_features, in_features, bits)
    assert unpacked.dtype == torch.int64
    assert unpacked.shape == (out_features, in_features)
    assert torch.equal(unpacked, codes)


def test_pack_codes_accepts_required_dtypes_and_validates():
    base = torch.tensor([[0, 1, 2, 3, 4], [5, 6, 7, 0, 1]], dtype=torch.int64)
    expected = codec.pack_codes(base, 3)
    for dtype in (torch.uint8, torch.int32, torch.int64):
        packed = codec.pack_codes(base.to(dtype), 3)
        assert packed.dtype == torch.int32
        assert torch.equal(packed, expected)
        assert torch.equal(codec.unpack_codes(packed, 2, 5, 3), base)

    for bad_dtype in (torch.float32, torch.float64, torch.bool):
        with pytest.raises(TypeError):
            codec.pack_codes(torch.zeros((2, 5), dtype=bad_dtype), 3)
    with pytest.raises(TypeError):
        codec.pack_codes([[0, 1, 2, 3, 4]], 3)
    with pytest.raises(ValueError):
        codec.pack_codes(torch.zeros((5,), dtype=torch.int32), 3)
    with pytest.raises(ValueError):
        codec.pack_codes(torch.zeros((2, 5, 1), dtype=torch.int32), 3)
    with pytest.raises(ValueError):
        codec.pack_codes(torch.zeros((0, 5), dtype=torch.int32), 3)
    with pytest.raises(ValueError):
        codec.pack_codes(torch.zeros((2, 0), dtype=torch.int32), 3)
    with pytest.raises(ValueError):
        codec.pack_codes(torch.tensor([[-1, 0, 1, 2, 3]], dtype=torch.int32), 3)
    with pytest.raises(ValueError):
        codec.pack_codes(torch.tensor([[0, 1, 2, 3, 8]], dtype=torch.int32), 3)
    with pytest.raises(ValueError):
        codec.pack_codes(torch.tensor([[0, 1, 2, 3, 16]], dtype=torch.int32), 4)
    with pytest.raises(ValueError):
        codec.pack_codes(base, 2)


def test_unpack_codes_validates_dtype_shape_and_bits():
    packed = torch.zeros((3, 2), dtype=torch.int32)
    assert codec.unpack_codes(packed, 2, 31, 3).shape == (2, 31)
    for bad_dtype in (torch.uint8, torch.int64, torch.float32):
        with pytest.raises(TypeError):
            codec.unpack_codes(torch.zeros((3, 2), dtype=bad_dtype), 2, 31, 3)
    for bad_shape in (
        torch.zeros((2, 2), dtype=torch.int32),
        torch.zeros((4, 2), dtype=torch.int32),
        torch.zeros((3, 3), dtype=torch.int32),
        torch.zeros((3,), dtype=torch.int32),
        torch.zeros((1, 3, 2), dtype=torch.int32),
    ):
        with pytest.raises(ValueError):
            codec.unpack_codes(bad_shape, 2, 31, 3)
    with pytest.raises(ValueError):
        codec.unpack_codes(packed, 0, 31, 3)
    with pytest.raises(ValueError):
        codec.unpack_codes(packed, 2, 0, 3)
    with pytest.raises(ValueError):
        codec.unpack_codes(packed, 2, 31, 2)
    with pytest.raises(TypeError):
        codec.unpack_codes([[0, 0, 0], [0, 0, 0]], 2, 31, 3)


def test_zero_center_indices_ties_and_stability():
    codebook = torch.tensor(
        [
            [3.0, -1.0, 1.0, 2.0],
            [0.0, -0.0, 0.0, 5.0],
            [10.0, -2.0, 2.0, -3.0],
        ],
        dtype=torch.float32,
    )
    indices = codec.zero_center_indices(codebook)
    assert indices.dtype == torch.int64
    assert indices.shape == (3,)
    assert indices.tolist() == [1, 0, 1]
    assert codec.zero_center_indices(codebook.double()).tolist() == [1, 0, 1]

    for bad in (
        torch.tensor([1.0, 2.0]),
        torch.empty((0, 4), dtype=torch.float32),
        torch.zeros((2, 0), dtype=torch.float32),
    ):
        with pytest.raises(ValueError):
            codec.zero_center_indices(bad)
    with pytest.raises(TypeError):
        codec.zero_center_indices([[1.0, 2.0]])
    with pytest.raises(TypeError):
        codec.zero_center_indices(torch.tensor([[1, 2]], dtype=torch.int64))
    for nonfinite in (float("nan"), float("inf")):
        bad = codebook.clone()
        bad[0, 0] = nonfinite
        with pytest.raises(ValueError):
            codec.zero_center_indices(bad)


def test_validate_codes():
    codes = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.int64)
    for dtype in (torch.uint8, torch.int32, torch.int64):
        assert codec.validate_codes(codes.to(dtype), 1, 5, 3) is None

    with pytest.raises(TypeError):
        codec.validate_codes(torch.zeros((1, 5), dtype=torch.float32), 1, 5, 3)
    with pytest.raises(TypeError):
        codec.validate_codes(torch.zeros((1, 5), dtype=torch.bool), 1, 5, 3)
    with pytest.raises(TypeError):
        codec.validate_codes([[0, 1, 2, 3, 4]], 1, 5, 3)
    with pytest.raises(ValueError):
        codec.validate_codes(torch.zeros((1, 4), dtype=torch.int32), 1, 5, 3)
    with pytest.raises(ValueError):
        codec.validate_codes(torch.zeros((2, 5), dtype=torch.int32), 1, 5, 3)
    with pytest.raises(ValueError):
        codec.validate_codes(torch.zeros((5,), dtype=torch.int32), 1, 5, 3)
    with pytest.raises(ValueError):
        codec.validate_codes(torch.tensor([[0, 1, 2, 3, 8]], dtype=torch.int32), 1, 5, 3)
    with pytest.raises(ValueError):
        codec.validate_codes(torch.tensor([[-1, 0, 1, 2, 3]], dtype=torch.int32), 1, 5, 3)
    with pytest.raises(ValueError):
        codec.validate_codes(codes, 0, 5, 3)
    with pytest.raises(ValueError):
        codec.validate_codes(codes, 1, 5, 2)


def _valid_squeezellm_tensors(out_features=4, in_features=40, bits=4):
    words = codec.packed_words(in_features, bits)
    packed = torch.zeros((words, out_features), dtype=torch.int32)
    centers = 1 << bits
    codebook = torch.linspace(-2.0, 2.0, centers, dtype=torch.float32).repeat(out_features, 1)
    rows = torch.tensor([0, 0, 1, 3, 3], dtype=torch.int32)
    cols = torch.tensor([2, 5, 7], dtype=torch.int32)
    vals = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
    return packed, codebook, rows, cols, vals


def test_validate_squeezellm_tensors_accepts_and_rejects():
    for bits in (3, 4):
        tensors = _valid_squeezellm_tensors(bits=bits)
        assert codec.validate_squeezellm_tensors(*tensors, in_features=40, out_features=4, bits=bits) is None

    packed, codebook, rows, cols, vals = _valid_squeezellm_tensors()

    def check(bad_tensors, in_features=40, out_features=4, bits=4):
        with pytest.raises((TypeError, ValueError)):
            codec.validate_squeezellm_tensors(
                *bad_tensors,
                in_features=in_features,
                out_features=out_features,
                bits=bits,
            )

    def replace(index, value):
        tensors = [packed, codebook, rows, cols, vals]
        tensors[index] = value
        return tensors

    check(replace(0, packed.to(torch.int64)))
    check(replace(0, torch.zeros((packed.shape[0] + 1, 4), dtype=torch.int32)))
    check(replace(0, torch.zeros((packed.shape[0], 3), dtype=torch.int32)))
    check(replace(0, torch.zeros((packed.shape[0],), dtype=torch.int32)))
    check(replace(0, None))

    check(replace(1, codebook.to(torch.float64)))
    check(replace(1, torch.zeros((4, codebook.shape[1] - 1), dtype=torch.float32)))
    check(replace(1, torch.zeros((5, codebook.shape[1]), dtype=torch.float32)))
    for nonfinite in (float("nan"), float("inf")):
        bad_codebook = codebook.clone()
        bad_codebook[0, 0] = nonfinite
        check(replace(1, bad_codebook))

    check(replace(2, rows.to(torch.int64)))
    check(replace(2, torch.zeros((4,), dtype=torch.int32)))
    check(replace(2, torch.tensor([1, 1, 2, 3, 3], dtype=torch.int32)))
    check(replace(2, torch.tensor([0, 2, 1, 3, 3], dtype=torch.int32)))
    check(replace(2, torch.tensor([0, 0, 1, 2, 2], dtype=torch.int32)))

    check(replace(3, cols.to(torch.int64)))
    check(replace(3, cols.reshape(1, 3)))
    check(replace(3, torch.tensor([-1, 5, 7], dtype=torch.int32)))
    check(replace(3, torch.tensor([2, 5, 40], dtype=torch.int32)))
    check(replace(3, torch.tensor([2, 5, 5], dtype=torch.int32)))
    check(replace(3, torch.tensor([2, 7, 5], dtype=torch.int32)))
    check(replace(4, vals.to(torch.float64)))
    check(replace(4, torch.zeros((2,), dtype=torch.float32)))
    for nonfinite in (float("nan"), float("inf")):
        bad_vals = vals.clone()
        bad_vals[0] = nonfinite
        check(replace(4, bad_vals))
    check(replace(0, [[0, 0, 0]]))

    # Duplicates across row boundaries are valid; only within-row order matters.
    boundary_duplicates = (
        packed,
        codebook,
        torch.tensor([0, 1, 2, 3, 3], dtype=torch.int32),
        torch.tensor([1, 1, 1], dtype=torch.int32),
        torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32),
    )
    assert (
        codec.validate_squeezellm_tensors(
            *boundary_duplicates,
            in_features=40,
            out_features=4,
            bits=4,
        )
        is None
    )

    # Empty residuals are valid with zero row offsets.
    empty_sparse = (
        packed,
        codebook,
        torch.zeros((5,), dtype=torch.int32),
        torch.empty((0,), dtype=torch.int32),
        torch.empty((0,), dtype=torch.float32),
    )
    assert codec.validate_squeezellm_tensors(*empty_sparse, in_features=40, out_features=4, bits=4) is None


def test_decode_rows_single_csr_entry():
    bits = 4
    in_features = 32
    out_features = 1
    codebook = torch.linspace(-3.0, 4.0, 16, dtype=torch.float32).reshape(1, 16)
    codes = torch.tensor(
        [[(index * 3 + 1) % 16 for index in range(in_features)]],
        dtype=torch.int64,
    )
    packed = codec.pack_codes(codes, bits)
    rows = torch.tensor([0, 1], dtype=torch.int32)
    cols = torch.tensor([10], dtype=torch.int32)
    vals = torch.tensor([4.75], dtype=torch.float32)

    expected = codebook[0][codes[0]].clone()
    expected[10] = expected[10] + vals[0]

    actual = codec.decode_rows(packed, codebook, rows, cols, vals, 0, 1, in_features, bits)
    assert actual.dtype == torch.float32
    assert actual.shape == (1, 32)
    assert actual.device == packed.device
    torch.testing.assert_close(actual, expected.unsqueeze(0), rtol=0, atol=0)
    full = codec.decode_weight(packed, codebook, rows, cols, vals, out_features, in_features, bits)
    torch.testing.assert_close(full, expected.unsqueeze(0), rtol=0, atol=0)


@pytest.mark.parametrize("bits", [3, 4])
def test_decode_rows_tiles_and_sparse_residuals(bits):
    out_features = 5
    in_features = 37
    generator = torch.Generator().manual_seed(2000 + bits)
    codes = torch.randint(
        0,
        1 << bits,
        (out_features, in_features),
        generator=generator,
        dtype=torch.int64,
    )
    centers = 1 << bits
    base = torch.linspace(-2.0, 2.0, centers, dtype=torch.float32)
    row_offsets = torch.arange(out_features, dtype=torch.float32).unsqueeze(1) * 0.25
    codebook = (base.unsqueeze(0) + row_offsets).clone()
    packed = codec.pack_codes(codes, bits)

    rows = torch.tensor([0, 0, 3, 3, 4, 7], dtype=torch.int32)
    cols = torch.tensor([0, 5, 10, 36, 1, 2, 7], dtype=torch.int32)
    vals = torch.tensor([0.5, -1.25, 2.0, 3.25, -0.75, 1.5, 0.25], dtype=torch.float32)

    expected = codebook.gather(1, codes).clone()
    entries = [
        (1, 0, 0.5),
        (1, 5, -1.25),
        (1, 10, 2.0),
        (3, 36, 3.25),
        (4, 1, -0.75),
        (4, 2, 1.5),
        (4, 7, 0.25),
    ]
    for row, col, value in entries:
        expected[row, col] = expected[row, col] + value

    full = codec.decode_weight(
        packed,
        codebook,
        rows,
        cols,
        vals,
        out_features,
        in_features,
        bits,
    )
    assert full.dtype == torch.float32
    assert full.shape == (out_features, in_features)
    torch.testing.assert_close(full, expected, rtol=0, atol=0)

    for start, stop in ((0, 2), (2, 4), (4, 5), (0, 5)):
        tile = codec.decode_rows(
            packed,
            codebook,
            rows,
            cols,
            vals,
            start,
            stop,
            in_features,
            bits,
        )
        assert tile.shape == (stop - start, in_features)
        assert tile.dtype == torch.float32
        torch.testing.assert_close(tile, expected[start:stop], rtol=0, atol=0)

    for start in (0, 2, 5):
        empty = codec.decode_rows(
            packed,
            codebook,
            rows,
            cols,
            vals,
            start,
            start,
            in_features,
            bits,
        )
        assert empty.shape == (0, in_features)
        assert empty.dtype == torch.float32
        assert empty.device == packed.device


@pytest.mark.parametrize("bits", [3, 4])
def test_decode_empty_sparse_and_empty_tile(bits):
    out_features = 4
    in_features = 31
    generator = torch.Generator().manual_seed(3000 + bits)
    codes = torch.randint(
        0,
        1 << bits,
        (out_features, in_features),
        generator=generator,
        dtype=torch.int64,
    )
    codebook = torch.linspace(-1.0, 1.0, 1 << bits, dtype=torch.float32).repeat(out_features, 1)
    packed = codec.pack_codes(codes, bits)
    rows = torch.zeros((out_features + 1,), dtype=torch.int32)
    cols = torch.empty((0,), dtype=torch.int32)
    vals = torch.empty((0,), dtype=torch.float32)

    expected = codebook.gather(1, codes)
    actual = codec.decode_weight(
        packed,
        codebook,
        rows,
        cols,
        vals,
        out_features,
        in_features,
        bits,
    )
    assert torch.equal(actual, expected)
    tile = codec.decode_rows(
        packed,
        codebook,
        rows,
        cols,
        vals,
        1,
        3,
        in_features,
        bits,
    )
    assert torch.equal(tile, expected[1:3])

    empty_tile = codec.decode_rows(
        packed,
        codebook,
        rows,
        cols,
        vals,
        2,
        2,
        in_features,
        bits,
    )
    assert empty_tile.shape == (0, in_features)
    assert empty_tile.dtype == torch.float32
    assert empty_tile.device == packed.device


def test_decode_validation_of_bounds_and_tensors():
    out_features = 3
    in_features = 8
    bits = 4
    packed = torch.zeros(
        (codec.packed_words(in_features, bits), out_features),
        dtype=torch.int32,
    )
    codebook = torch.ones((out_features, 1 << bits), dtype=torch.float32)
    rows = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    cols = torch.tensor([2], dtype=torch.int32)
    vals = torch.tensor([0.5], dtype=torch.float32)

    for start, stop in (
        (-1, 0),
        (0, 4),
        (2, 1),
        (True, 1),
        (0, 1.0),
    ):
        with pytest.raises((TypeError, ValueError)):
            codec.decode_rows(
                packed,
                codebook,
                rows,
                cols,
                vals,
                start,
                stop,
                in_features,
                bits,
            )

    bad_calls = [
        (
            packed.to(torch.int64),
            codebook,
            rows,
            cols,
            vals,
        ),
        (
            packed,
            codebook.double(),
            rows,
            cols,
            vals,
        ),
        (
            packed,
            torch.ones((out_features, 8), dtype=torch.float32),
            rows,
            cols,
            vals,
        ),
        (
            packed,
            codebook,
            torch.tensor([0, 0, 1], dtype=torch.int32),
            cols,
            vals,
        ),
        (
            packed,
            codebook,
            rows,
            cols,
            torch.tensor([float("nan")], dtype=torch.float32),
        ),
        (
            packed,
            codebook,
            rows,
            torch.tensor([in_features], dtype=torch.int32),
            vals,
        ),
    ]
    for bad in bad_calls:
        with pytest.raises((TypeError, ValueError)):
            codec.decode_rows(*bad, 0, 1, in_features, bits)

    valid = codec.decode_rows(packed, codebook, rows, cols, vals, 0, 1, in_features, bits)
    assert valid.shape == (1, in_features)

    with pytest.raises(TypeError):
        codec.decode_rows(None, codebook, rows, cols, vals, 0, 1, in_features, bits)
    with pytest.raises(TypeError):
        codec.decode_rows(packed, None, rows, cols, vals, 0, 1, in_features, bits)
    with pytest.raises(ValueError):
        codec.decode_rows(
            packed,
            torch.ones((16,), dtype=torch.float32),
            rows,
            cols,
            vals,
            0,
            1,
            in_features,
            bits,
        )

    with pytest.raises(ValueError):
        codec.decode_weight(
            packed,
            codebook,
            rows,
            cols,
            vals,
            2,
            in_features,
            bits,
        )
    with pytest.raises(ValueError):
        codec.decode_weight(
            packed,
            codebook,
            rows,
            cols,
            vals,
            out_features,
            33,
            bits,
        )
    with pytest.raises(ValueError):
        codec.decode_weight(
            packed,
            codebook,
            rows,
            cols,
            vals,
            out_features,
            in_features,
            2,
        )


def test_payload_bytes_and_stored_bpw_exact():
    assert codec.payload_bytes(4, 8, 4) == 340
    assert codec.stored_bpw(4, 8, 4) == 85.0
    assert codec.payload_bytes(4, 8, 4, nnz=3, include_bias=True) == 380
    assert codec.stored_bpw(4, 8, 4, nnz=3, include_bias=True) == 95.0

    assert codec.payload_bytes(2, 33, 3, nnz=2, include_bias=True) == 148
    assert codec.stored_bpw(2, 33, 3, nnz=2, include_bias=True) == (8.0 * 148 / (2 * 33))

    # The denominator is the original width, not the padded multiple of 32.
    assert codec.payload_bytes(1, 31, 4) == 88
    assert codec.stored_bpw(1, 31, 4) == (8.0 * 88 / 31)

    base = codec.payload_bytes(5, 33, 4, nnz=0)
    assert codec.payload_bytes(5, 33, 4, nnz=2) == base + 16
    assert codec.payload_bytes(5, 33, 4, nnz=0, include_bias=True) == base + 20
    assert codec.payload_bytes(5, 33, 4, nnz=2, include_bias=True) == base + 36
    assert codec.stored_bpw(5, 33, 4, nnz=2, include_bias=True) == (8.0 * (base + 36) / (5 * 33))

    for args in (
        (0, 8, 4),
        (4, 0, 4),
        (4, 8, 2),
        (4, 8, 5),
        (4, 8, True),
    ):
        with pytest.raises(ValueError):
            codec.payload_bytes(*args)
        with pytest.raises(ValueError):
            codec.stored_bpw(*args)
    with pytest.raises(ValueError):
        codec.payload_bytes(4, 8, 4, nnz=-1)
    with pytest.raises(ValueError):
        codec.payload_bytes(4, 8, 4, nnz=True)
    with pytest.raises(ValueError):
        codec.payload_bytes(4, 8, 4, nnz=1.0)
    with pytest.raises(ValueError):
        codec.payload_bytes(4, 8, 2, nnz=0, include_bias=1)
