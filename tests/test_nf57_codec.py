# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bit-exactness tests for the NF57 lossless FP64 codec."""

from __future__ import annotations

import pytest
import torch

from gptqmodel_nfx import nf57


DTYPE = torch.float64

ADVERSARIAL = [
    0x0000000000000000,
    0x8000000000000000,
    0x0000000000000001,
    0x000FFFFFFFFFFFFF,
    0x7FF0000000000000,
    0xFFF0000000000000,
    0x7FF8000000000000,
    0x7FFFFFFFFFFFFFFF,
    0x7FEFFFFFFFFFFFFF,
]


def _bits(w):
    return w.contiguous().view(torch.int64)


def _from_bits(bits):
    return bits.to(torch.int64).view(torch.float64)


def _bits_tensor(values):
    signed = [v - (1 << 64) if v >= (1 << 63) else v for v in values]
    return torch.tensor(signed, dtype=torch.int64)


def _random_bit_matrix(n, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    hi = torch.randint(0, 1 << 32, (n, k), generator=g, dtype=torch.int64)
    lo = torch.randint(0, 1 << 32, (n, k), generator=g, dtype=torch.int64)
    return _from_bits((hi << 32) | lo)


def _matrix(patterns):
    pad = (-len(patterns)) % 8
    return _from_bits(_bits_tensor(list(patterns) + [0] * pad)).reshape(-1, 8)


def _assert_bit_exact(got, want):
    assert got.shape == want.shape
    assert got.dtype == want.dtype
    assert torch.equal(_bits(got), _bits(want)), "bit patterns differ"


def test_constants():
    assert nf57.NAME == "nf57"
    assert nf57.VALUE_BITS == 57
    assert nf57.GROUP_BYTES == 57
    assert nf57.SPEC.dtype == torch.float64
    assert nf57.SPEC.total_bits == 64
    assert nf57.SPEC.exp_bits == 11
    assert nf57.SPEC.mantissa_bits == 52
    assert nf57.SPEC.max_exp_base == 1016


def test_adversarial_patterns_round_trip():
    w = _matrix(ADVERSARIAL)
    packed, escapes, exp_base = nf57.encode(w)
    assert packed.shape == (w.shape[0], 57)
    assert packed.dtype == torch.uint8
    assert escapes.shape[0] >= 1
    _assert_bit_exact(nf57.decode(packed, escapes, exp_base, n=w.shape[0], k=8), w)


def test_adversarial_patterns_multi_group():
    patterns = ADVERSARIAL + [0x3FF0000000000000, 0xBFF0000000000000]
    w = _matrix(patterns)
    packed, escapes, exp_base = nf57.encode(w)
    _assert_bit_exact(nf57.decode(packed, escapes, exp_base), w)


def test_random_adversarial_bits_round_trip():
    w = _random_bit_matrix(32, 64, seed=1234)
    packed, escapes, exp_base = nf57.encode(w)
    _assert_bit_exact(nf57.decode(packed, escapes, exp_base), w)


def test_random_normal_weights_round_trip():
    g = torch.Generator().manual_seed(7)
    w = torch.randn(16, 128, generator=g, dtype=torch.float64)
    packed, escapes, exp_base = nf57.encode(w)
    assert escapes.shape[0] == 0
    _assert_bit_exact(nf57.decode(packed, escapes, exp_base), w)


@pytest.mark.parametrize("exp_base", [0, 500, 1016])
def test_forced_exp_base_round_trip(exp_base):
    g = torch.Generator().manual_seed(11)
    w = torch.randn(8, 32, generator=g, dtype=torch.float64)
    packed, escapes, chosen = nf57.encode(w, exp_base=exp_base)
    assert chosen == exp_base
    _assert_bit_exact(nf57.decode(packed, escapes, exp_base), w)


def test_shape_validation():
    with pytest.raises(ValueError):
        nf57.encode(torch.zeros(2, 12, dtype=torch.float64))
    with pytest.raises(ValueError):
        nf57.encode(torch.zeros(8, dtype=torch.float64))
    with pytest.raises(TypeError):
        nf57.encode(torch.zeros(2, 8, dtype=torch.float32))


def _read_escape_index(packed, group):
    meta_bytes = 5
    b = packed[group, meta_bytes : meta_bytes + 4].to(torch.int64)
    return int(b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24))


def test_escape_table_wide_span():
    wide = [0x0000000000000001, 0x7FEFFFFFFFFFFFFF] * 4
    bits = _bits_tensor(wide).repeat(2, 1)
    w = _from_bits(bits)
    packed, escapes, exp_base = nf57.encode(w)

    assert escapes.shape == (2, 8)
    assert torch.equal(escapes, bits)
    assert _read_escape_index(packed, 0) == 0
    assert _read_escape_index(packed, 1) == 1
    _assert_bit_exact(nf57.decode(packed, escapes, exp_base), w)


def test_linear_matches_dense_oracle():
    g = torch.Generator().manual_seed(21)
    x = torch.randn(4, 64, generator=g, dtype=torch.float64)
    w = torch.randn(16, 64, generator=g, dtype=torch.float64)
    bias = torch.randn(16, generator=g, dtype=torch.float64)
    packed, escapes, exp_base = nf57.encode(w)

    got = nf57.linear(x, packed, escapes, exp_base, bias=bias)
    want = x @ w.T + bias
    assert got.dtype == torch.float64
    assert torch.equal(got, want)


def test_linear_without_bias():
    g = torch.Generator().manual_seed(22)
    x = torch.randn(3, 16, generator=g, dtype=torch.float64)
    w = torch.randn(8, 16, generator=g, dtype=torch.float64)
    packed, escapes, exp_base = nf57.encode(w)
    assert torch.equal(nf57.linear(x, packed, escapes, exp_base), x @ w.T)


def test_nf57_linear_module():
    g = torch.Generator().manual_seed(31)
    x = torch.randn(4, 64, generator=g, dtype=DTYPE)
    w = torch.randn(16, 64, generator=g, dtype=DTYPE)
    bias = torch.randn(16, generator=g, dtype=DTYPE)
    packed, escapes, base = nf57.encode(w)

    module = nf57.NF57Linear(packed, escapes, base, n=16, k=64, bias=bias)
    assert torch.equal(module(x), nf57.linear(x, packed, escapes, base, bias=bias))

    assert not hasattr(module, "weight")
    for name, tensor in list(module.named_buffers()) + list(module.named_parameters()):
        assert tensor.numel() != 16 * 64, f"{name} holds a dense weight"
    assert set(module.state_dict()) == {"packed", "escapes", "exp_base", "bias"}


def test_storage_bytes_accounting():
    g = torch.Generator().manual_seed(41)
    w = torch.randn(8, 64, generator=g, dtype=DTYPE)
    packed, escapes, _ = nf57.encode(w)
    expected = packed.nbytes + escapes.nbytes
    assert nf57.storage_bytes(packed, escapes) == expected
    assert nf57.storage_bytes(packed, escapes) == 8 * 8 * 57


def test_bits_per_weight():
    g = torch.Generator().manual_seed(51)
    w = torch.randn(64, 256, generator=g, dtype=DTYPE)
    packed, escapes, _ = nf57.encode(w)
    bits_per_weight = 8 * nf57.storage_bytes(packed, escapes) / w.numel()
    print(f"\nnf57 payload bits/weight={bits_per_weight:.6f} (escapes={escapes.shape[0]})")
    assert 57 <= bits_per_weight <= 64
