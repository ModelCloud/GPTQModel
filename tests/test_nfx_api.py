# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Unified NFXX API tests for FP32 (NF28) and FP64 (NF57)."""

from __future__ import annotations

import pytest
import torch

import gptqmodel_nfx as nfx


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["nf28", "nf57"])
def test_encode_decode_dispatch_is_bit_exact(dtype):
    torch.manual_seed(0)
    weight = torch.randn(32, 128, dtype=dtype)
    packed, escapes, exp_base = nfx.encode(weight)
    decoded = nfx.decode(packed, escapes, exp_base, dtype)
    int_dtype = torch.int32 if dtype == torch.float32 else torch.int64
    assert torch.equal(decoded.view(int_dtype), weight.view(int_dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["nf28", "nf57"])
def test_linear_dispatch_matches_dense(dtype):
    torch.manual_seed(0)
    weight = torch.randn(32, 128, dtype=dtype)
    x = torch.randn(4, 128, dtype=dtype)
    bias = torch.randn(32, dtype=dtype)
    packed, escapes, exp_base = nfx.encode(weight)
    assert torch.equal(nfx.linear(x, packed, escapes, exp_base, bias=bias), x @ weight.T + bias)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["nf28", "nf57"])
def test_nfx_linear_from_weight(dtype):
    torch.manual_seed(0)
    weight = torch.randn(16, 64, dtype=dtype)
    bias = torch.randn(16, dtype=dtype)
    x = torch.randn(3, 64, dtype=dtype)
    layer = nfx.NFXLinear.from_weight(weight, bias)
    assert torch.equal(layer(x), x @ weight.T + bias)
    assert "weight" not in dict(layer.named_buffers())
    assert layer.packed.dtype == torch.uint8


def test_unsupported_dtype_raises():
    with pytest.raises(TypeError):
        nfx.encode(torch.zeros(4, 16, dtype=torch.float16))
    with pytest.raises(TypeError):
        nfx.format_for(torch.bfloat16)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=["nf28", "nf57"])
def test_linear_blocked_matches_linear(dtype):
    torch.manual_seed(0)
    weight = torch.randn(40, 64, dtype=dtype)
    x = torch.randn(3, 64, dtype=dtype)
    bias = torch.randn(40, dtype=dtype)
    packed, escapes, exp_base = nfx.encode(weight)
    expected = nfx.linear(x, packed, escapes, exp_base, bias=bias)
    actual = nfx.linear_blocked(x, packed, escapes, exp_base, bias=bias, row_block=7)
    # Row blocking changes the GEMM shape, so BLAS may pick a different
    # reduction order; the decoded weights are still exact.
    rtol, atol = (1e-5, 1e-5) if dtype == torch.float32 else (1e-12, 1e-12)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def test_format_metadata():
    assert nfx.NF28.value_bits == 28 and nfx.NF28.group_bytes == 28
    assert nfx.NF57.value_bits == 57 and nfx.NF57.group_bytes == 57
    assert set(nfx.FORMATS) == {"nf28", "nf57"}
