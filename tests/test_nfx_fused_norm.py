# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fused NF12/NF28/NF57 decode + vector norm tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_nfx import nf28, nf57
from gptqmodel_nfx.fused_norm import vector_norm
from gptqmodel_nfx.nf12 import codec


try:
    import mlx.core as mx
except Exception:  # pragma: no cover - exercised on hosts without MLX
    mx = None

requires_metal = pytest.mark.skipif(
    mx is None or not mx.metal.is_available(),
    reason="MLX Metal backend is unavailable",
)


def _nf28(shape=(64, 128), seed=0):
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(*shape, dtype=torch.float32, generator=generator)
    packed, escapes, exp_base = nf28.encode(weight)
    return weight, packed, escapes, exp_base


def _nf12(shape=(32, 128), seed=1):
    generator = torch.Generator().manual_seed(seed)
    weight = torch.randn(*shape, dtype=torch.bfloat16, generator=generator)
    packed, escapes, exp_base = codec.encode(weight)
    return weight, packed, escapes, exp_base


@requires_metal
@pytest.mark.parametrize("ord", [2, 3])
def test_nf28_matches_decode_then_torch(ord):
    _, packed, escapes, exp_base = _nf28()
    dense = nf28.decode(packed, escapes, exp_base)
    expected = torch.linalg.vector_norm(dense, ord=ord, dim=-1)
    got = vector_norm(packed, escapes, exp_base, torch.float32, ord=ord, dim=-1)
    assert got.dtype == torch.float32
    torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-6)


@requires_metal
@pytest.mark.parametrize("ord", [2, 3])
def test_nf12_matches_decode_then_torch_with_bf16_rounding(ord):
    _, packed, escapes, exp_base = _nf12()
    dense = codec.decode(packed, escapes, exp_base)
    expected = torch.linalg.vector_norm(dense, ord=ord, dim=-1)
    got = vector_norm(packed, escapes, exp_base, torch.bfloat16, ord=ord, dim=-1)
    assert got.dtype == torch.bfloat16
    # The reduction is FP32; only the final result is rounded to BF16.
    torch.testing.assert_close(got.float(), expected.float(), rtol=2**-7, atol=0.0)


@requires_metal
def test_nf28_global_norm_and_keepdim():
    _, packed, escapes, exp_base = _nf28()
    dense = nf28.decode(packed, escapes, exp_base)
    for dim, keepdim, shape in (
        (None, False, ()),
        (None, True, (1, 1)),
        (-1, False, (dense.shape[0],)),
        (-1, True, (dense.shape[0], 1)),
    ):
        got = vector_norm(
            packed,
            escapes,
            exp_base,
            torch.float32,
            dim=dim,
            keepdim=keepdim,
        )
        expected = torch.linalg.vector_norm(dense, ord=2, dim=dim, keepdim=keepdim)
        assert tuple(got.shape) == shape
        torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-6)


@requires_metal
def test_nf12_global_norm_and_keepdim():
    _, packed, escapes, exp_base = _nf12()
    dense = codec.decode(packed, escapes, exp_base)
    for dim, keepdim, shape in (
        (None, False, ()),
        (None, True, (1, 1)),
        (-1, False, (dense.shape[0],)),
        (-1, True, (dense.shape[0], 1)),
    ):
        got = vector_norm(
            packed,
            escapes,
            exp_base,
            torch.bfloat16,
            dim=dim,
            keepdim=keepdim,
        )
        expected = torch.linalg.vector_norm(dense, ord=2, dim=dim, keepdim=keepdim)
        assert tuple(got.shape) == shape
        assert got.dtype == torch.bfloat16
        torch.testing.assert_close(got.float(), expected.float(), rtol=2**-7, atol=0.0)


@requires_metal
def test_nf28_escape_groups_are_decoded_in_kernel():
    weight = torch.ones(32, 128, dtype=torch.float32)
    weight[0, 0] = 2.0**-100
    weight[0, 1] = 2.0**100
    weight[3, 5] = -0.0
    packed, escapes, exp_base = nf28.encode(weight)
    assert escapes.numel() > 0
    dense = nf28.decode(packed, escapes, exp_base)
    expected = torch.linalg.vector_norm(dense, ord=2, dim=-1)
    got = vector_norm(packed, escapes, exp_base, torch.float32, dim=-1)
    torch.testing.assert_close(got, expected, rtol=1e-6, atol=1e-6)


@requires_metal
def test_nf12_escape_groups_are_decoded_in_kernel():
    weight = torch.ones(32, 128, dtype=torch.bfloat16)
    weight[0, 0] = torch.tensor(2.0**50, dtype=torch.bfloat16)
    weight[0, 1] = torch.tensor(2.0**-50, dtype=torch.bfloat16)
    packed, escapes, exp_base = codec.encode(weight)
    assert escapes.numel() > 0
    dense = codec.decode(packed, escapes, exp_base)
    expected = torch.linalg.vector_norm(dense, ord=2, dim=-1)
    got = vector_norm(packed, escapes, exp_base, torch.bfloat16, dim=-1)
    torch.testing.assert_close(got.float(), expected.float(), rtol=2**-7, atol=0.0)


@requires_metal
def test_fused_path_does_not_call_dense_decode_or_torch_norm(monkeypatch):
    _, packed28, escapes28, base28 = _nf28()
    _, packed12, escapes12, base12 = _nf12()

    def boom(*args, **kwargs):
        raise AssertionError("dense decode must not run on the fused path")

    import gptqmodel_nfx

    monkeypatch.setattr(gptqmodel_nfx, "decode", boom)
    monkeypatch.setattr(nf28, "decode", boom)
    monkeypatch.setattr(codec, "decode", boom)
    monkeypatch.setattr(torch.linalg, "vector_norm", boom)

    fused28 = vector_norm(packed28, escapes28, base28, torch.float32, dim=-1)
    fused12 = vector_norm(packed12, escapes12, base12, torch.bfloat16, dim=-1)
    assert fused28.shape == (packed28.shape[0],)
    assert fused12.shape == (packed12.shape[0],)


def test_torch_fallback_when_mlx_is_absent(monkeypatch):
    import gptqmodel_nfx.fused_norm as fused_norm

    monkeypatch.setattr(fused_norm, "_load_mlx", lambda: None)

    _, packed, escapes, exp_base = _nf28()
    got = vector_norm(packed, escapes, exp_base, torch.float32, dim=-1)
    expected = torch.linalg.vector_norm(nf28.decode(packed, escapes, exp_base), ord=2, dim=-1)
    torch.testing.assert_close(got, expected, rtol=0.0, atol=0.0)

    _, packed, escapes, exp_base = _nf12()
    got = vector_norm(packed, escapes, exp_base, torch.bfloat16, dim=-1)
    expected = torch.linalg.vector_norm(codec.decode(packed, escapes, exp_base), ord=2, dim=-1)
    torch.testing.assert_close(got, expected, rtol=0.0, atol=0.0)

    weight = torch.randn(16, 64, dtype=torch.float64)
    packed, escapes, exp_base = nf57.encode(weight)
    got = vector_norm(packed, escapes, exp_base, torch.float64, dim=-1)
    expected = torch.linalg.vector_norm(nf57.decode(packed, escapes, exp_base), ord=2, dim=-1)
    torch.testing.assert_close(got, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("kwargs", [{"ord": 1}, {"ord": 4}, {"dim": 0}, {"dim": 2}])
def test_rejects_unsupported_ord_and_dim(kwargs):
    _, packed, escapes, exp_base = _nf28(shape=(16, 64))
    with pytest.raises(ValueError):
        vector_norm(packed, escapes, exp_base, torch.float32, **kwargs)


def test_rejects_bad_envelope():
    _, packed, escapes, exp_base = _nf28(shape=(16, 64))
    with pytest.raises(TypeError):
        vector_norm(packed, escapes, exp_base, torch.int32)
    with pytest.raises(TypeError):
        vector_norm(packed, escapes.to(torch.int64), exp_base, torch.float32)
    with pytest.raises(ValueError):
        vector_norm(packed, escapes, 10000, torch.float32)
    with pytest.raises(ValueError):
        vector_norm(packed, escapes, -1, torch.float32)
    with pytest.raises(ValueError):
        vector_norm(packed, escapes, exp_base, torch.float32, n=17)
    with pytest.raises(ValueError):
        vector_norm(packed, escapes, exp_base, torch.float32, k=65)
    with pytest.raises(ValueError):
        vector_norm(packed.reshape(-1), escapes, exp_base, torch.float32)
    with pytest.raises(TypeError):
        vector_norm(packed, torch.empty((0, 4), dtype=torch.int32), exp_base, torch.float32)


def test_rejects_corrupt_escape_index():
    _, packed, escapes, exp_base = _nf28(shape=(16, 64))
    assert escapes.numel() == 0
    corrupt = packed.clone()
    groups = corrupt.reshape(-1, 28)
    groups[0, :9] = 0
    with pytest.raises(ValueError, match="escape index out of range"):
        vector_norm(corrupt, escapes, exp_base, torch.float32, dim=-1)


def test_module_imports_without_mlx():
    repo = Path(__file__).resolve().parents[1]
    code = (
        "import sys; sys.modules['mlx'] = None; "
        "import gptqmodel_nfx.fused_norm as f; "
        "assert f.vector_norm.__name__ == 'vector_norm'"
    )
    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        cwd=repo,
        env={**os.environ, "PYTHONPATH": str(repo)},
    )
