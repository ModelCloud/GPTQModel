# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bit-exactness and accounting tests for the NF28 FP32 codec."""

from __future__ import annotations

import pytest
import torch

from gptqmodel_nfx import nf28


def bits(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int32)


def assert_bit_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype == torch.float32
    assert torch.equal(bits(actual), bits(expected)), "bit patterns differ"


def roundtrip(w: torch.Tensor, exp_base: int | None = None):
    packed, escapes, base = nf28.encode(w, exp_base)
    out = nf28.decode(packed, escapes, base)
    return out, packed, escapes, base


SPECIAL_PATTERNS = [
    0x00000000,  # +0
    0x80000000,  # -0
    0x00000001,  # smallest positive subnormal
    0x007FFFFF,  # largest positive subnormal
    0x7F800000,  # +Inf
    0xFF800000,  # -Inf
    0x7FC00000,  # quiet NaN
    0x7FFFFFFF,  # NaN with all payload bits set
    0x7F7FFFFF,  # max finite normal
    0xFF7FFFFF,  # min finite normal
]


def test_adversarial_random_bit_patterns_roundtrip():
    torch.manual_seed(0)
    n, k = 64, 64
    raw = torch.randint(0, 2**32, (n, k), dtype=torch.int64).to(torch.int32)
    raw = raw.reshape(-1)
    specials = torch.tensor(SPECIAL_PATTERNS, dtype=torch.int64).to(torch.int32)
    raw[: specials.numel()] = specials
    w = raw.view(torch.float32).reshape(n, k)

    out, packed, escapes, base = roundtrip(w)
    assert_bit_equal(out, w)
    assert packed.dtype == torch.uint8
    assert packed.shape == (n, k // 8 * nf28.GROUP_BYTES)
    assert escapes.shape[1] == 8


def test_random_normal_weights_roundtrip():
    torch.manual_seed(1)
    w = torch.randn(32, 128, dtype=torch.float32)
    out, _, _, _ = roundtrip(w)
    assert_bit_equal(out, w)


@pytest.mark.parametrize("exp_base", [0, 60, 120])
def test_forced_exp_base_roundtrip(exp_base: int):
    torch.manual_seed(2)
    w = torch.randn(16, 32, dtype=torch.float32)
    out, _, _, base = roundtrip(w, exp_base)
    assert base == exp_base
    assert_bit_equal(out, w)


def test_shape_validation():
    w = torch.randn(4, 8, dtype=torch.float32)
    with pytest.raises(ValueError):
        nf28.encode(torch.randn(4, 12, dtype=torch.float32))  # K % 8 != 0
    with pytest.raises(ValueError):
        nf28.encode(torch.randn(8, dtype=torch.float32))  # not 2-D
    with pytest.raises(TypeError):
        nf28.encode(w.to(torch.float64))  # wrong dtype
    with pytest.raises(TypeError):
        nf28.encode(w.to(torch.float16))


def test_escape_table_wide_exponent_span():
    w = torch.ones(2, 8, dtype=torch.float32)
    w[0, 0] = 1.0
    w[0, 1] = 2.0**-100  # exponent 27 vs 127: span far exceeds the 4-bit window
    packed, escapes, base = nf28.encode(w)

    assert escapes.shape[0] >= 1
    out = nf28.decode(packed, escapes, base)
    assert_bit_equal(out, w)

    # Group 0 must be escaped: its 5-byte meta plane is zeroed and the 32-bit
    # index lives in the first four bytes of the mantissa plane.
    meta_bytes = 5
    assert torch.equal(packed[0, :meta_bytes], torch.zeros(meta_bytes, dtype=torch.uint8))
    idx = int(packed[0, meta_bytes]) | (int(packed[0, meta_bytes + 1]) << 8) | (
        int(packed[0, meta_bytes + 2]) << 16
    ) | (int(packed[0, meta_bytes + 3]) << 24)
    assert 0 <= idx < escapes.shape[0]
    assert torch.equal(escapes[idx], bits(w)[0, :8].to(escapes.dtype))


def test_linear_matches_dense_oracle():
    torch.manual_seed(3)
    n, k, m = 16, 64, 8
    w = torch.randn(n, k, dtype=torch.float32)
    x = torch.randn(m, k, dtype=torch.float32)
    bias = torch.randn(n, dtype=torch.float32)
    packed, escapes, base = nf28.encode(w)

    out = nf28.linear(x, packed, escapes, base, bias=bias)
    oracle = x @ w.T + bias
    assert out.dtype == torch.float32
    assert torch.equal(out, oracle)


def test_nf28_linear_module():
    torch.manual_seed(4)
    n, k, m = 12, 32, 5
    w = torch.randn(n, k, dtype=torch.float32) * 0.1
    x = torch.randn(m, k, dtype=torch.float32) * 0.1
    bias = torch.randn(n, dtype=torch.float32) * 0.1
    packed, escapes, base = nf28.encode(w)

    layer = nf28.NF28Linear(packed, escapes, base, n=n, k=k, bias=bias)
    expected = nf28.linear(x, packed, escapes, base, bias=bias)
    assert torch.equal(layer(x), expected)

    # No dense weight parameter/buffer is retained.
    names = dict(layer.named_parameters())
    names.update(dict(layer.named_buffers()))
    assert "weight" not in names
    for name, tensor in names.items():
        if tensor is not None and tensor.dtype == torch.float32:
            assert tensor.numel() != n * k, f"{name} looks like a dense weight cache"


def test_storage_bytes_accounting():
    torch.manual_seed(5)
    n, k = 16, 64
    w = torch.randn(n, k, dtype=torch.float32) * 1000.0
    packed, escapes, _ = nf28.encode(w)
    total = nf28.storage_bytes(packed, escapes)
    expected = packed.nbytes + escapes.nbytes
    assert total == expected
    assert packed.numel() == n * (k // 8) * nf28.GROUP_BYTES


def test_bits_per_weight_random_normal():
    torch.manual_seed(6)
    n, k = 256, 512
    w = torch.randn(n, k, dtype=torch.float32) * 0.02
    packed, escapes, _ = nf28.encode(w)
    total = nf28.storage_bytes(packed, escapes)
    bits_per_weight = 8 * total / (n * k)
    groups = n * k // 8
    escape_rate = escapes.shape[0] / groups
    print(f"nf28 payload bits/weight={bits_per_weight:.4f} escape_rate={escape_rate:.6f}")
    assert bits_per_weight <= 32
    assert abs(bits_per_weight - 28) < 0.08
