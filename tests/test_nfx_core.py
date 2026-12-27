# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Generic NFXX codec core tests.

The concrete NF28 (FP32) and NF57 (FP64) formats are covered by
``tests/test_nf28_codec.py`` and ``tests/test_nf57_codec.py``. These tests pin
the shared bit layout, exponent-base search, escape table and chunking.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel_nfx.core import (
    GROUP,
    NFXSpec,
    choose_exp_base,
    decode_matrix,
    encode_matrix,
    escape_counts_all_bases,
    storage_bytes,
)


FP32 = NFXSpec("nf28", torch.float32, 32, 8, 23)
FP64 = NFXSpec("nf57", torch.float64, 64, 11, 52)


def _adversarial(spec: NFXSpec, n: int, k: int, seed: int = 0) -> torch.Tensor:
    bits = spec.total_bits
    generator = torch.Generator().manual_seed(seed)
    raw = torch.randint(-(1 << (bits - 1)), (1 << (bits - 1)) - 1, (n, k), dtype=torch.int64, generator=generator)
    if bits == 32:
        edge = [0x00000000, 0x80000000, 0x00000001, 0x807FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0x7FFFFFFF]
    else:
        edge = [
            0x0000000000000000,
            0x8000000000000000,
            0x0000000000000001,
            0x800FFFFFFFFFFFFF,
            0x7FF0000000000000,
            0xFFF0000000000000,
            0x7FF8000000000000,
            0x7FFFFFFFFFFFFFFF,
        ]
    raw.view(-1)[: len(edge)] = torch.tensor(edge, dtype=torch.uint64).view(torch.int64)
    int_dtype = torch.int32 if bits == 32 else torch.int64
    return raw.to(int_dtype).view(spec.dtype)


@pytest.mark.parametrize("spec", [FP32, FP64], ids=["nf28", "nf57"])
def test_layout_is_byte_aligned(spec):
    assert spec.value_bits == (28 if spec.total_bits == 32 else 57)
    assert spec.group_bytes == (28 if spec.total_bits == 32 else 57)
    assert GROUP * spec.value_bits == spec.group_bytes * 8


@pytest.mark.parametrize("spec", [FP32, FP64], ids=["nf28", "nf57"])
@pytest.mark.parametrize("shape", [(16, 64), (32, 128), (64, 256)])
def test_adversarial_roundtrip_is_bit_exact(spec, shape):
    n, k = shape
    weight = _adversarial(spec, n, k)
    packed, escapes, base = encode_matrix(weight, spec)
    assert packed.dtype == torch.uint8
    assert packed.shape == (n, k // GROUP * spec.group_bytes)
    assert escapes.dtype == spec.int_dtype
    assert escapes.shape[1] == GROUP
    assert 0 <= base <= spec.max_exp_base

    decoded = decode_matrix(packed, escapes, base, spec)
    int_dtype = torch.int32 if spec.total_bits == 32 else torch.int64
    assert torch.equal(decoded.view(int_dtype), weight.contiguous().view(int_dtype))


@pytest.mark.parametrize("spec", [FP32, FP64], ids=["nf28", "nf57"])
def test_forced_base_roundtrips(spec):
    weight = _adversarial(spec, 16, 64, seed=7)
    for base in (0, spec.max_exp_base // 2, spec.max_exp_base):
        packed, escapes, chosen = encode_matrix(weight, spec, exp_base=base)
        assert chosen == base
        decoded = decode_matrix(packed, escapes, base, spec)
        int_dtype = torch.int32 if spec.total_bits == 32 else torch.int64
        assert torch.equal(decoded.view(int_dtype), weight.view(int_dtype))


@pytest.mark.parametrize("spec", [FP32, FP64], ids=["nf28", "nf57"])
def test_escape_table_roundtrips_wide_exponent_span(spec):
    # One row mixes tiny subnormals with huge normals so no single 16-exponent
    # window can hold the group; those groups must escape and still be exact.
    weight = torch.zeros(8, 16, dtype=spec.dtype)
    weight[0, 0] = torch.finfo(spec.dtype).tiny
    weight[0, 1] = torch.finfo(spec.dtype).max
    packed, escapes, base = encode_matrix(weight, spec)
    assert escapes.shape[0] > 0
    decoded = decode_matrix(packed, escapes, base, spec)
    int_dtype = torch.int32 if spec.total_bits == 32 else torch.int64
    assert torch.equal(decoded.view(int_dtype), weight.view(int_dtype))


@pytest.mark.parametrize("spec", [FP32, FP64], ids=["nf28", "nf57"])
def test_chunking_matches_single_chunk(spec):
    weight = _adversarial(spec, 32, 128, seed=11)
    full = encode_matrix(weight, spec, chunk_groups=1 << 20)
    chunked = encode_matrix(weight, spec, chunk_groups=3)
    assert torch.equal(full[0], chunked[0])
    assert torch.equal(full[1], chunked[1])
    assert full[2] == chunked[2]


@pytest.mark.parametrize("spec", [FP32, FP64], ids=["nf28", "nf57"])
def test_shape_and_dtype_validation(spec):
    with pytest.raises(ValueError):
        encode_matrix(torch.zeros(4, 12, dtype=spec.dtype), spec)
    with pytest.raises(ValueError):
        encode_matrix(torch.zeros(12, dtype=spec.dtype), spec)
    wrong = torch.float64 if spec.dtype == torch.float32 else torch.float32
    with pytest.raises(TypeError):
        encode_matrix(torch.zeros(4, 16, dtype=wrong), spec)


@pytest.mark.parametrize("spec", [FP32, FP64], ids=["nf28", "nf57"])
def test_base_search_matches_brute_force(spec):
    weight = _adversarial(spec, 16, 64, seed=5)
    bits = weight.view(torch.int32 if spec.total_bits == 32 else torch.int64).to(torch.int64)
    groups = bits.reshape(-1, GROUP)
    counts = escape_counts_all_bases(groups, spec)
    assert counts.shape == (spec.max_exp_base + 1,)
    assert int(counts.argmin()) == choose_exp_base(groups, spec)
    assert int(counts.min()) <= int(counts[choose_exp_base(groups, spec)])


@pytest.mark.parametrize("spec, packed_bytes, escape_bytes", [(FP32, 28, 32), (FP64, 57, 64)])
def test_storage_bytes_accounting(spec, packed_bytes, escape_bytes):
    weight = torch.ones((2, GROUP), dtype=spec.dtype)
    packed, escapes, _ = encode_matrix(weight, spec)
    assert storage_bytes(packed, escapes, spec) == 2 * packed_bytes

    weight[0, 0] = 2.0**-20
    packed, escapes, _ = encode_matrix(weight, spec)
    assert escapes.shape == (1, GROUP)
    assert storage_bytes(packed, escapes, spec) == 2 * packed_bytes + escape_bytes
