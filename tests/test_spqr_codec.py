# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Clean-room SpQR codec tests against independent bit and byte oracles."""

from __future__ import annotations

import math

import pytest
import torch

from gptqmodel.quantization import spqr_codec as codec


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _oracle_pack(values, bits):
    cols = len(values[0])
    nbytes = math.ceil(cols * bits / 8)
    out = []
    for row in values:
        data = bytearray(nbytes)
        for col, value in enumerate(row):
            for bit in range(bits):
                if (value >> bit) & 1:
                    position = col * bits + bit
                    data[position // 8] |= 1 << (position % 8)
        out.append(list(data))
    return out


def test_layout_constants_and_bit_packing_oracle():
    assert codec.SPQR_LAYOUT_VERSION == "spqr-v1"
    assert codec.SPQR_BITS == 3
    assert codec.SPQR_GROUP_SIZE == 16
    assert codec.SPQR_ROW_GROUP_SIZE == 16
    assert codec.packed_bytes(1, 3) == 1
    assert codec.packed_bytes(3, 3) == 2
    assert codec.packed_bytes(16, 3) == 6

    codes = torch.tensor([[1, 0, 1], [7, 7, 7]], dtype=torch.int64)
    packed = codec.pack_codes(codes, bits=3)
    assert packed.dtype == torch.uint8
    assert packed.shape == (2, 2)
    assert packed.tolist() == _oracle_pack(codes.tolist(), 3)
    assert codec.unpack_codes(packed, 2, 3, bits=3).tolist() == codes.tolist()


@pytest.mark.parametrize("device", DEVICES)
def test_pack_unpack_random_roundtrip(device):
    generator = torch.Generator().manual_seed(17)
    codes = torch.randint(0, 8, (7, 33), generator=generator).to(device)
    packed = codec.pack_codes(codes, bits=3)
    assert packed.shape == (7, codec.packed_bytes(33, 3))
    assert torch.equal(codec.unpack_codes(packed, 7, 33, bits=3), codes)


def test_pack_rejects_bad_values_and_shapes():
    good = torch.zeros((2, 4), dtype=torch.int64)
    with pytest.raises(ValueError):
        codec.pack_codes(good.to(torch.bool), bits=3)
    for value in (-1, 8):
        bad = torch.zeros((2, 4), dtype=torch.int64)
        bad[0, 0] = value
        with pytest.raises(ValueError):
            codec.pack_codes(bad, bits=3)
    with pytest.raises(ValueError):
        codec.pack_codes(torch.zeros((2, 4), dtype=torch.float32), bits=3)
    with pytest.raises(ValueError):
        codec.pack_codes(torch.zeros((4,), dtype=torch.int64), bits=3)


def test_group_code_pack_roundtrip():
    s_codes = torch.randint(0, 8, (5, 3), generator=torch.Generator().manual_seed(3))
    z_codes = torch.randint(0, 8, (5, 3), generator=torch.Generator().manual_seed(4))
    packed = codec.pack_group_codes(s_codes, z_codes)
    assert packed.shape == (5, codec.packed_bytes(6, 3))
    s_out, z_out = codec.unpack_group_codes(packed, 5, 3)
    assert torch.equal(s_out, s_codes)
    assert torch.equal(z_out, z_codes)


def test_payload_bytes_and_stored_bpw():
    out_features, in_features = 16, 16
    groups = codec.spqr_group_count(in_features)
    row_groups = codec.spqr_row_group_count(out_features)
    assert groups == 1 and row_groups == 1
    no_outliers = codec.spqr_payload_bytes(out_features, in_features, 0)
    expected = (
        out_features * codec.packed_bytes(in_features, 3)
        + out_features * codec.packed_bytes(2 * groups, 3)
        + 8 * row_groups * groups
        + 4 * (out_features + 1)
    )
    assert no_outliers == expected
    with_outliers = codec.spqr_payload_bytes(out_features, in_features, 5)
    assert with_outliers == expected + 5 * (4 + 2)
    assert codec.spqr_stored_bpw(out_features, in_features, 0) == pytest.approx(
        8 * expected / (out_features * in_features)
    )


def _valid_payload(device="cpu", out_features=4, in_features=8):
    groups = codec.spqr_group_count(in_features)
    row_groups = codec.spqr_row_group_count(out_features)
    qweight = torch.zeros(
        (out_features, codec.packed_bytes(in_features, 3)),
        dtype=torch.uint8,
        device=device,
    )
    group_codes = torch.zeros(
        (out_features, codec.packed_bytes(2 * groups, 3)),
        dtype=torch.uint8,
        device=device,
    )
    ss = torch.ones((row_groups, groups), dtype=torch.float16, device=device)
    zs = torch.zeros_like(ss)
    sz = torch.ones_like(ss)
    zz = torch.zeros_like(ss)
    rows = torch.tensor([0, 1, 1, 2, 2], dtype=torch.int32, device=device)
    cols = torch.tensor([1, 5], dtype=torch.int32, device=device)
    vals = torch.tensor([2.0, -3.0], dtype=torch.float16, device=device)
    return qweight, group_codes, ss, zs, sz, zz, rows, cols, vals


@pytest.mark.parametrize("device", DEVICES)
def test_decode_matches_independent_scalar_oracle(device):
    qweight, group_codes, ss, zs, sz, zz, rows, cols, vals = _valid_payload(device)
    # Distinct secondary parameters expose swapped ss/sz or zs/zz fields.
    ss.copy_(torch.tensor([[0.5]], dtype=torch.float16))
    zs.copy_(torch.tensor([[0.25]], dtype=torch.float16))
    sz.copy_(torch.tensor([[1.5]], dtype=torch.float16))
    zz.copy_(torch.tensor([[0.75]], dtype=torch.float16))
    q_codes = torch.randint(0, 8, (4, 8), dtype=torch.int64)
    s_codes = torch.tensor([[2], [4], [6], [0]], dtype=torch.int64)
    z_codes = torch.tensor([[1], [3], [5], [7]], dtype=torch.int64)
    qweight.copy_(codec.pack_codes(q_codes, bits=3))
    group_codes.copy_(codec.pack_group_codes(s_codes, z_codes))

    decoded = codec.decode_spqr_weight(
        qweight,
        group_codes,
        ss,
        zs,
        sz,
        zz,
        rows,
        cols,
        vals,
        out_features=4,
        in_features=8,
    )
    expected = torch.empty((4, 8), dtype=torch.float64, device=device)
    for r in range(4):
        rb = r // 16
        scale = float(ss[rb, 0]) * (int(s_codes[r, 0]) - float(zs[rb, 0]))
        zero = float(sz[rb, 0]) * (int(z_codes[r, 0]) - float(zz[rb, 0]))
        for c in range(8):
            expected[r, c] = scale * (float(q_codes[r, c]) - zero)
    expected[0, 1] = float(vals[0])
    expected[2, 5] = float(vals[1])
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)


def test_validate_rejects_corrupt_metadata():
    args = _valid_payload()
    codec.validate_spqr_tensors(*args, out_features=4, in_features=8)

    bad = list(args)
    bad[6] = torch.tensor([0, 1, 2, 1, 2], dtype=torch.int32)
    with pytest.raises(ValueError, match="rows"):
        codec.validate_spqr_tensors(*bad, out_features=4, in_features=8)

    bad = list(args)
    bad[6] = torch.tensor([0, 2, 2, 2, 2], dtype=torch.int32)
    bad[7] = torch.tensor([1, 1], dtype=torch.int32)
    with pytest.raises(ValueError, match="sorted"):
        codec.validate_spqr_tensors(*bad, out_features=4, in_features=8)

    bad = list(args)
    bad[7] = torch.tensor([1, 8], dtype=torch.int32)
    with pytest.raises(ValueError, match="out of range"):
        codec.validate_spqr_tensors(*bad, out_features=4, in_features=8)

    bad = list(args)
    bad[8] = torch.tensor([float("nan"), 0.0], dtype=torch.float16)
    with pytest.raises(ValueError, match="finite"):
        codec.validate_spqr_tensors(*bad, out_features=4, in_features=8)
