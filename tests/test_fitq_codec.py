# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FITQ codec against the normative vectors of FORMAT.md §6.8 (CC BY 4.0, Morrowmake)."""

import json
import math
import struct
from pathlib import Path

import pytest
import torch

from gptqmodel.quantization import fitq_codec as codec


VECTORS = json.loads((Path(__file__).parent / "fixtures" / "fitq_spec_vectors.json").read_text())["vectors"]


def _id(v):
    return f"{v['code']}-ring{v['ring']}"


@pytest.mark.parametrize("vector", VECTORS, ids=_id)
def test_spec_vector(vector):
    code = codec.get_code(vector["code"])
    n = vector["ring"]
    words = torch.tensor(vector["words"], dtype=torch.int64).unsqueeze(0)
    q = codec.decode_rings(words, code, n)[0].to(torch.int64)
    prefix = vector["q_prefix"]
    assert q[: len(prefix)].tolist() == prefix
    assert int(q.sum()) == vector["sum"]
    assert int(((torch.arange(n) + 1) * q).sum()) & 0xFFFFFFFF == vector["check"]
    assert bool(codec.check_pad_bits(code, words, n)[0])
    if "w_f32" in vector:
        unit = code.default_unit
        assert int.from_bytes(struct.pack("<f", unit), "little") == int(vector["unit_f32"], 16)
        s_row = torch.tensor([int(vector["srow_f16"], 16)], dtype=torch.int16).view(torch.float16)
        w = codec.ring_values(q[:8], code, unit, s_row)
        assert [int(b) & 0xFFFFFFFF for b in w.view(torch.int32).tolist()] == vector["w_f32"]


@pytest.mark.parametrize("bits", (0x0, 0x80000000, 0x3F800000, 0x1, 0x7F7FFFFF, 0x7F800000, 0x3C99E99B, 0x3E14F4B8))
def test_f32_matches_torch_bit_view(bits):
    signed = bits - (1 << 32) if bits >> 31 else bits
    want = torch.tensor([signed], dtype=torch.int32).view(torch.float32).item()
    assert struct.pack("<f", codec._f32(bits)) == struct.pack("<f", want)


@pytest.mark.parametrize("name", sorted(codec.CODES))
@pytest.mark.parametrize("n_values", (32, 160, 256))
def test_all_zero_stream_decodes_to_zero(name, n_values):
    code = codec.get_code(name)
    words = torch.zeros(3, code.words_per_ring(n_values), dtype=torch.int64)
    assert int(codec.decode_rings(words, code, n_values).sum()) == 0


def test_nonzero_pad_bits_are_detected():
    code = codec.get_code("t2p5")
    vector = next(v for v in VECTORS if v["code"] == "t2p5" and v["ring"] == 32)
    words = torch.tensor(vector["words"], dtype=torch.int64).unsqueeze(0)
    assert bool(codec.check_pad_bits(code, words, 32)[0])
    words[0, -1] |= 1
    assert not bool(codec.check_pad_bits(code, words, 32)[0])


@pytest.mark.parametrize("name", sorted(codec.CODES))
def test_reference_encoder_round_trips_and_beats_a_random_stream(name):
    code = codec.get_code(name)
    torch.manual_seed(0)
    x = torch.randn(4, 256)
    words, q = codec.encode_rings_reference(codec.q_targets(x, code, code.default_unit), code, keep=32)
    assert torch.equal(codec.decode_rings(words, code, 256), q)
    mse = ((q.float() - code.centre) * code.default_unit - x).square().mean()
    rand = torch.randint(0, 2**32, words.shape, dtype=torch.int64)
    rand_mse = ((codec.decode_rings(rand, code, 256).float() - code.centre) * code.default_unit - x).square().mean()
    assert mse < 0.25 * rand_mse
    # Split-trellis fine bits use every legal value without touching pad bits.
    assert bool(codec.check_pad_bits(code, words, 256).all())


def test_rotation_round_trip_and_signs():
    torch.manual_seed(0)
    w = torch.randn(48, 96, dtype=torch.float64)
    sin = codec.random_signs(96, 1).double()
    sout = codec.random_signs(48, 2).double()
    rot = codec.to_rotated_basis(w, sin, 32, sout, 16)
    back = codec.from_rotated_basis(rot, sin, 32, sout, 16)
    assert torch.allclose(back, w, atol=1e-12)
    # Orthonormal rotation: Frobenius norm preserved.
    assert torch.allclose(rot.norm(), w.norm())
    packed = codec.pack_signs(sin)
    assert torch.equal(codec.unpack_signs(packed, 96).double(), sin)


def test_tile_order_matches_format():
    m = torch.arange(32 * 48).reshape(32, 48)
    tiles = codec.matrix_to_tiles(m)
    # Tile (0, 1): rows 0..15, columns 16..31; value p is row p // 16, column p % 16.
    assert tiles[1, 17].item() == m[1, 17].item()
    assert torch.equal(codec.tiles_to_matrix(tiles, 32, 48), m)


@pytest.mark.parametrize("name", sorted(codec.CODES))
def test_row_tiled_decode_matches_the_full_matrix(name):
    code = codec.get_code(name)
    torch.manual_seed(0)
    rows, columns = 48, 64
    tiles = (rows // codec.TILE) * (columns // codec.TILE)
    streams = torch.randint(0, 2**32, (tiles, code.W), dtype=torch.int64)
    s_row = torch.rand(rows, dtype=torch.float32).to(torch.float16)
    full = codec.dequantize_rotated(streams, code, code.default_unit, s_row, rows, columns)

    for start, end in ((0, 16), (16, 32), (0, rows), (32, 48)):
        part = codec.dequantize_rotated_rows(
            streams, code, code.default_unit, s_row, rows, columns, start, end
        )
        assert torch.equal(part, full[start:end])

    with pytest.raises(ValueError):
        codec.dequantize_rotated_rows(streams, code, code.default_unit, s_row, rows, columns, 4, 20)


def _legacy_hadamard_blocks(x, block):
    """The pre-fix in-place butterfly, used as the ordinary-input control."""

    shape = x.shape
    work = x.reshape(-1, x.shape[-1] // block, block).clone()
    h = 1
    while h < block:
        view = work.view(work.shape[0], work.shape[1], block // (2 * h), 2, h)
        a = view[..., 0, :]
        b = view[..., 1, :]
        old_a = a.clone()
        a.add_(b)
        b.neg_()
        b.add_(old_a)
        del old_a
        h *= 2
    work.mul_(1.0 / math.sqrt(block))
    return work.reshape(shape)


def _legacy_hadamard_blocks_grad(x, block):
    """The pre-fix autograd butterfly, used as the ordinary-input control."""

    shape = x.shape
    y = x.reshape(-1, x.shape[-1] // block, block)
    h = 1
    while h < block:
        y = y.reshape(y.shape[0], y.shape[1], block // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(y.shape[0], y.shape[1], block)
        h *= 2
    return (y * (1.0 / math.sqrt(block))).reshape(shape)


def _dense_hadamard(dim):
    matrix = torch.ones(1, 1, dtype=torch.float64)
    while matrix.shape[0] < dim:
        matrix = torch.cat(
            (torch.cat((matrix, matrix), dim=1), torch.cat((matrix, -matrix), dim=1)),
            dim=0,
        )
    return matrix


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
@pytest.mark.parametrize("block", (2, 16, 64, 128))
def test_hadamard_blocks_ordinary_rows_keep_legacy_bits(dtype, block):
    torch.manual_seed(11681)
    x = torch.randn(4, 3 * block, dtype=dtype) * 0.25
    expected = _legacy_hadamard_blocks(x, block)

    actual = codec.hadamard_blocks(x, block)
    assert torch.equal(actual, expected)

    owned = x.clone()
    actual_owned = codec._hadamard_blocks_owned(owned, block)
    assert torch.equal(actual_owned, expected)

    requires_grad = x.clone().requires_grad_(True)
    actual_grad = codec.hadamard_blocks(requires_grad, block)
    assert torch.equal(actual_grad.detach(), _legacy_hadamard_blocks_grad(x, block))


@pytest.mark.parametrize("block", (64, 128))
def test_hadamard_blocks_extreme_finite_rows_stay_finite(block):
    extreme = torch.full((2, block), 2.0**123, dtype=torch.float32)
    ordinary = torch.randn(2, block, dtype=torch.float32) * 0.5
    x = torch.cat((extreme, ordinary), dim=0)

    expected_wide = (extreme.double() @ _dense_hadamard(block).t()) / math.sqrt(block)
    assert torch.isfinite(expected_wide).all()
    expected_ordinary = _legacy_hadamard_blocks(ordinary, block)

    actual = codec.hadamard_blocks(x, block)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual[:2], expected_wide.float(), rtol=1e-6, atol=0)
    assert torch.equal(actual[2:], expected_ordinary)

    owned = x.clone()
    actual_owned = codec._hadamard_blocks_owned(owned, block)
    assert torch.equal(actual_owned, actual)


@pytest.mark.parametrize("block", (64, 128))
def test_hadamard_blocks_extreme_rows_keep_autograd(block):
    extreme = torch.full((2, block), 2.0**123, dtype=torch.float32)
    ordinary = torch.randn(2, block, dtype=torch.float32) * 0.5
    x = torch.cat((extreme, ordinary), dim=0).requires_grad_(True)
    y = codec.hadamard_blocks(x, block)
    assert torch.isfinite(y).all()

    weight = torch.randn_like(y)
    (y * weight).sum().backward()
    expected = (weight.double() @ _dense_hadamard(block)) / math.sqrt(block)
    torch.testing.assert_close(x.grad.double(), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("compiled", (False, True), ids=("eager", "compiled"))
def test_hadamard_blocks_backward_uses_gradient_range(compiled):
    block = 64
    x = torch.stack((torch.ones(block), torch.full((block,), 2.0**123))).requires_grad_()
    upstream = torch.full_like(x, 2.0**123)
    expected = (upstream.double() @ _dense_hadamard(block) / math.sqrt(block)).float()
    assert expected.isfinite().all()

    rotate = codec.hadamard_blocks
    if compiled:
        rotate = torch.compile(rotate, backend="aot_eager", fullgraph=True)
    (actual,) = torch.autograd.grad(rotate(x, block), x, upstream)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_hadamard_blocks_forward_ad_uses_tangent_range():
    block = 64
    x = torch.ones(block, requires_grad=True)
    tangent = torch.full_like(x, 2.0**123)
    expected = (tangent.double() @ _dense_hadamard(block) / math.sqrt(block)).float()
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(x, tangent)
        actual = torch.autograd.forward_ad.unpack_dual(codec.hadamard_blocks(dual, block)).tangent
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
