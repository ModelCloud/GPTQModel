# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""GPTVQ packed codec (gptvq-d2-v1) against independent scalar fixtures."""

from __future__ import annotations

import struct

import pytest
import torch

from gptqmodel.quantization import gptvq_codec as codec


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _valid_stored(device, out_features=8, in_features=256):
    groups = codec.validate_gptvq_dims(out_features, in_features)
    packed = torch.zeros((groups, codec.GPTVQ_GROUP_BYTES), dtype=torch.uint8, device=device)
    table = torch.zeros((groups, 16, 2), dtype=torch.int8, device=device)
    scale = torch.ones((groups,), dtype=torch.float32, device=device)
    return packed, table, scale


def test_layout_constants_and_stored_sizes():
    assert codec.GPTVQ_LAYOUT_VERSION == "gptvq-d2-v1"
    assert codec.GPTVQ_GROUP_ROWS == 8
    assert codec.GPTVQ_GROUP_COLUMNS == 256
    assert codec.GPTVQ_GROUP_SIZE == 2048
    assert codec.GPTVQ_VECTOR_SIZE == 2
    assert codec.GPTVQ_INDEX_BITS == 4
    assert codec.GPTVQ_CODEBOOK_SIZE == 16
    assert codec.GPTVQ_CODEBOOK_BITS == 8
    assert codec.GPTVQ_GROUP_BYTES == 512
    assert codec.GPTVQ_CODEBOOK_BYTES == 32
    assert codec.GPTVQ_SCALE_BYTES == 4
    assert codec.gptvq_group_bytes() == 512
    assert codec.gptvq_group_count(8, 256) == 1
    assert codec.gptvq_group_count(16, 512) == 4
    assert codec.validate_gptvq_dims(16, 512) == 4
    assert codec.gptvq_payload_bytes(8, 256) == 548
    assert codec.gptvq_stored_bpw(8, 256) == 2.140625
    assert codec.gptvq_payload_bytes(16, 512) == 2192
    assert codec.gptvq_stored_bpw(16, 512) == 2.140625


@pytest.mark.parametrize(
    "kwargs",
    [
        {"out_features": 9, "in_features": 256},
        {"out_features": 8, "in_features": 300},
        {"out_features": 8, "in_features": 256, "vector_size": 4},
        {"out_features": 8, "in_features": 256, "index_bits": 2},
        {"out_features": 8, "in_features": 256, "group_rows": 4},
        {"out_features": 8, "in_features": 256, "group_columns": 128},
    ],
)
def test_validate_dims_rejects_unsupported_geometry(kwargs):
    with pytest.raises(ValueError):
        codec.validate_gptvq_dims(**kwargs)
    with pytest.raises(ValueError):
        codec.gptvq_payload_bytes(**kwargs)


def test_invalid_group_count_and_group_bytes():
    with pytest.raises(ValueError):
        codec.gptvq_group_count(7, 256)
    with pytest.raises(ValueError):
        codec.gptvq_group_count(8, 257)
    with pytest.raises(ValueError):
        codec.gptvq_group_bytes(group_rows=4)
    with pytest.raises(ValueError):
        codec.gptvq_group_bytes(vector_size=4)
    with pytest.raises(ValueError):
        codec.gptvq_group_count(True, 256)


@pytest.mark.parametrize("device", DEVICES)
def test_pack_unpack_byte_fixture_and_order(device):
    indices = torch.zeros((2, 8, 128), dtype=torch.int64, device=device)
    indices[0, 0, 0] = 1
    indices[0, 0, 1] = 14
    indices[0, 1, 0] = 5
    indices[0, 1, 1] = 6
    indices[1, 7, 126] = 3
    indices[1, 7, 127] = 12
    packed = codec.pack_gptvq_indices(indices)
    assert packed.shape == (2, 512)
    assert packed.dtype == torch.uint8
    assert packed[0, 0].item() == 0xE1
    assert packed[0, 64].item() == 0x65
    assert packed[1, 7 * 64 + 63].item() == 0xC3
    unpacked = codec.unpack_gptvq_indices(packed)
    assert unpacked.dtype == torch.int64
    assert unpacked.shape == indices.shape
    assert torch.equal(unpacked, indices)


@pytest.mark.parametrize("device", DEVICES)
def test_pack_unpack_random_roundtrip(device):
    generator = torch.Generator(device="cpu").manual_seed(42)
    indices = torch.randint(0, 16, (3, 8, 128), generator=generator).to(device)
    packed = codec.pack_gptvq_indices(indices)
    unpacked = codec.unpack_gptvq_indices(packed)
    assert torch.equal(unpacked, indices)


def test_pack_rejects_bad_values_and_shapes():
    good = torch.zeros((1, 8, 128), dtype=torch.int64)
    with pytest.raises(ValueError):
        codec.pack_gptvq_indices([[[0]]])
    for value in (-1, 16):
        bad = good.clone()
        bad[0, 0, 0] = value
        with pytest.raises(ValueError):
            codec.pack_gptvq_indices(bad)
    with pytest.raises(ValueError):
        codec.pack_gptvq_indices(torch.zeros((1, 8, 128), dtype=torch.float32))
    with pytest.raises(ValueError):
        codec.pack_gptvq_indices(torch.zeros((1, 4, 128), dtype=torch.int64))


def test_unpack_rejects_bad_tensors():
    packed = torch.zeros((1, 512), dtype=torch.uint8)
    with pytest.raises(ValueError):
        codec.unpack_gptvq_indices(packed.to(torch.int8))
    with pytest.raises(ValueError):
        codec.unpack_gptvq_indices(torch.zeros((1, 511), dtype=torch.uint8))
    with pytest.raises(ValueError):
        codec.unpack_gptvq_indices(torch.zeros((512,), dtype=torch.uint8))


def test_codebook_scale_and_table_byte_fixture():
    codebook = torch.zeros((1, 16, 2), dtype=torch.float32)
    codebook[0, 0, 0] = 63.5
    codebook[0, 1, 0] = -1.0
    codebook[0, 1, 1] = 2.0
    table, scale = codec.quantize_gptvq_codebook(codebook)
    assert table.dtype == torch.int8
    assert scale.dtype == torch.float32
    assert table.shape == (1, 16, 2)
    assert scale.shape == (1,)
    assert table[0, 1].tolist() == [-2, 4]
    assert table[0, 1].view(torch.uint8).tolist() == [0xFE, 0x04]
    assert scale[0].item() == 0.5
    assert struct.pack("<f", scale[0].item()) == b"\x00\x00\x00\x3f"
    decoded = codec.decode_gptvq_codebook(table, scale)
    assert decoded[0, 1].tolist() == [-1.0, 2.0]


def test_codebook_zero_scale_and_round_to_even():
    zero_table, zero_scale = codec.quantize_gptvq_codebook(
        torch.zeros((2, 16, 2), dtype=torch.float32)
    )
    assert torch.equal(zero_table, torch.zeros_like(zero_table))
    assert torch.equal(zero_scale, torch.ones_like(zero_scale))

    codebook = torch.zeros((1, 16, 2), dtype=torch.float32)
    codebook[0, 0, 0] = 127.0
    codebook[0, 1, 0] = 2.5
    codebook[0, 1, 1] = 3.5
    codebook[0, 2, 0] = -2.5
    codebook[0, 2, 1] = -3.5
    table, scale = codec.quantize_gptvq_codebook(codebook)
    assert scale[0].item() == 1.0
    assert table[0, 0].tolist() == [127, 0]
    assert table[0, 1].tolist() == [2, 4]
    assert table[0, 2].tolist() == [-2, -4]


def test_codebook_rejects_nonfinite_overflow_and_underflow():
    with pytest.raises(ValueError):
        codec.quantize_gptvq_codebook(
            torch.tensor([[[float("nan"), 0.0]] * 16], dtype=torch.float32)
        )
    with pytest.raises(ValueError):
        codec.quantize_gptvq_codebook(
            torch.tensor([[[float("inf"), 0.0]] * 16], dtype=torch.float32)
        )
    big = torch.zeros((1, 16, 2), dtype=torch.float64)
    big[0, 0, 0] = 1e300
    with pytest.raises(ValueError):
        codec.quantize_gptvq_codebook(big)
    tiny = torch.zeros((1, 16, 2), dtype=torch.float32)
    tiny[0, 0, 0] = torch.nextafter(
        torch.tensor(0.0, dtype=torch.float32),
        torch.tensor(1.0, dtype=torch.float32),
    )
    with pytest.raises(ValueError):
        codec.quantize_gptvq_codebook(tiny)
    with pytest.raises(ValueError):
        codec.quantize_gptvq_codebook(torch.zeros((1, 16, 2), dtype=torch.int32))


def test_decode_weight_group_and_nibble_mapping():
    out_features, in_features = 16, 512
    groups = codec.validate_gptvq_dims(out_features, in_features)
    table = torch.zeros((groups, 16, 2), dtype=torch.int8)
    scale = torch.arange(1, groups + 1, dtype=torch.float32)
    indices = torch.zeros((groups, 8, 128), dtype=torch.int64)
    for g in range(groups):
        for r in range(8):
            for p in range(128):
                k = (g * 7 + r * 3 + p) % 16
                indices[g, r, p] = k
                table[g, k, 0] = g * 8 + k
                table[g, k, 1] = -(g * 8 + k)
    packed = codec.pack_gptvq_indices(indices)
    decoded = codec.decode_gptvq_weight(
        packed,
        table,
        scale,
        out_features=out_features,
        in_features=in_features,
        dtype=torch.float64,
    )
    assert decoded.shape == (out_features, in_features)
    assert decoded.dtype == torch.float64
    expected = torch.zeros((out_features, in_features), dtype=torch.float64)
    for row_block in range(2):
        for col_block in range(2):
            g = row_block * 2 + col_block
            for r in range(8):
                row = row_block * 8 + r
                for p in range(128):
                    col = col_block * 256 + 2 * p
                    k = int(indices[g, r, p])
                    expected[row, col] = float(scale[g]) * float(table[g, k, 0])
                    expected[row, col + 1] = float(scale[g]) * float(table[g, k, 1])
    assert torch.equal(decoded, expected)


def test_validate_tensors_accepts_valid_and_rejects_bad_shapes_dtypes():
    packed, table, scale = _valid_stored("cpu", 8, 256)
    codec.validate_gptvq_tensors(
        packed, table, scale, out_features=8, in_features=256
    )
    with pytest.raises(ValueError):
        codec.validate_gptvq_tensors(
            packed.to(torch.int8), table, scale, out_features=8, in_features=256
        )
    with pytest.raises(ValueError):
        codec.validate_gptvq_tensors(
            torch.zeros((1, 511), dtype=torch.uint8),
            table,
            scale,
            out_features=8,
            in_features=256,
        )
    with pytest.raises(ValueError):
        codec.validate_gptvq_tensors(
            packed, table.to(torch.int16), scale, out_features=8, in_features=256
        )
    with pytest.raises(ValueError):
        codec.validate_gptvq_tensors(
            packed, table, scale.to(torch.float64), out_features=8, in_features=256
        )
    with pytest.raises(ValueError):
        codec.validate_gptvq_tensors(
            packed,
            table,
            torch.zeros_like(scale),
            out_features=8,
            in_features=256,
        )
    with pytest.raises(ValueError):
        codec.validate_gptvq_tensors(
            packed,
            table,
            torch.tensor([float("nan")], dtype=torch.float32),
            out_features=8,
            in_features=256,
        )
    overflow_table = table.clone()
    overflow_table[0, 0, 0] = 127
    overflow_scale = scale.clone()
    overflow_scale[0] = torch.finfo(torch.float32).max
    with pytest.raises(ValueError):
        codec.validate_gptvq_tensors(
            packed,
            overflow_table,
            overflow_scale,
            out_features=8,
            in_features=256,
        )


def test_safetensors_byte_roundtrip_and_payload_bytes():
    from safetensors.torch import load_file, save_file

    packed, table, scale = _valid_stored("cpu", 8, 256)
    assert packed.numel() * packed.element_size() == 512
    assert table.numel() * table.element_size() == 32
    assert scale.numel() * scale.element_size() == 4
    assert (
        packed.numel() * packed.element_size()
        + table.numel() * table.element_size()
        + scale.numel() * scale.element_size()
        == codec.gptvq_payload_bytes(8, 256)
    )
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "payload.safetensors"
        save_file(
            {
                "gptvq_indices": packed,
                "gptvq_codebook": table,
                "gptvq_codebook_scale": scale,
            },
            str(path),
        )
        loaded = load_file(str(path))
    for key, original in (
        ("gptvq_indices", packed),
        ("gptvq_codebook", table),
        ("gptvq_codebook_scale", scale),
    ):
        assert torch.equal(loaded[key].view(torch.uint8), original.view(torch.uint8))
