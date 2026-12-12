# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Parity and fallback tests for fused NFX decode + Cholesky."""

from __future__ import annotations

import pytest
import torch

from gptqmodel_nfx import fused_cholesky, nf12, nf28, nf57


try:  # MLX is Apple-only; the module must still import without it.
    import mlx.core as mx
except ImportError:  # pragma: no cover - non-Apple hosts
    mx = None


def _metal_ready() -> bool:
    return (
        mx is not None
        and mx.metal.is_available()
        and torch.backends.mps.is_available()
    )


needs_metal = pytest.mark.skipif(
    not _metal_ready(), reason="needs MLX Metal and an MPS device"
)


def _spd(n: int, dtype: torch.dtype, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    a = torch.randn(n, n, generator=generator)
    if dtype is torch.bfloat16:
        # BF16 rounding can break a barely SPD matrix, so add a wide margin.
        return (a @ a.T + float(2 * n) * torch.eye(n)).to(dtype)
    return (a @ a.T + float(n) * torch.eye(n)).to(dtype)


def _packed(matrix: torch.Tensor):
    codec = nf12.codec if matrix.dtype is torch.bfloat16 else nf28
    packed, escapes, exp_base = codec.encode(matrix)
    decoded = codec.decode(
        packed, escapes, exp_base, n=matrix.shape[0], k=matrix.shape[1]
    )
    return packed, escapes, exp_base, decoded


@needs_metal
@pytest.mark.parametrize("n", [32, 64, 96, 128])
@pytest.mark.parametrize("upper", [False, True])
def test_nf28_matches_decode_then_torch(n, upper):
    matrix = _spd(n, torch.float32)
    packed, escapes, exp_base, decoded = _packed(matrix)

    # NF28 is lossless: the fused kernel must consume exactly these bits.
    assert torch.equal(decoded.view(torch.int32), matrix.view(torch.int32))

    expected = torch.linalg.cholesky(decoded, upper=upper)
    actual = fused_cholesky.cholesky(
        packed, escapes, exp_base, torch.float32, upper=upper
    )
    assert actual.dtype is torch.float32
    assert actual.shape == matrix.shape
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-4)


@needs_metal
@pytest.mark.parametrize("n", [64, 128])
@pytest.mark.parametrize("upper", [False, True])
def test_nf12_matches_decode_then_torch(n, upper):
    matrix = _spd(n, torch.bfloat16)
    packed, escapes, exp_base, decoded = _packed(matrix)
    expected = torch.linalg.cholesky(decoded.float(), upper=upper)

    actual = fused_cholesky.cholesky(
        packed, escapes, exp_base, torch.bfloat16, upper=upper
    )
    assert actual.dtype is torch.float32
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-4)


@needs_metal
@pytest.mark.parametrize("n", [64, 128])
def test_cholesky_inverse_matches_torch(n):
    matrix = _spd(n, torch.float32)
    packed, escapes, exp_base, decoded = _packed(matrix)
    factor = torch.linalg.cholesky(decoded.float())

    for upper in (False, True):
        oriented = factor.mT.contiguous() if upper else factor
        expected = torch.cholesky_inverse(oriented, upper=upper)
        actual = fused_cholesky.cholesky_inverse(
            packed, escapes, exp_base, torch.float32, upper=upper
        )
        assert actual.dtype is torch.float32
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@needs_metal
def test_metal_path_does_not_use_the_python_decode(monkeypatch):
    """The Metal path decodes in one dispatch, never through ``_decode``."""

    n = 64
    matrix = _spd(n, torch.float32)
    packed, escapes, exp_base, _ = _packed(matrix)

    def forbidden(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("Metal Cholesky used the Python decoder")

    monkeypatch.setattr(fused_cholesky, "_decode", forbidden)

    actual = fused_cholesky.cholesky(packed, escapes, exp_base, torch.float32)
    assert actual.shape == matrix.shape


@needs_metal
def test_non_positive_definite_raises():
    n = 64
    matrix = _spd(n, torch.float32)
    matrix[0, 0] = -1.0
    packed, escapes, exp_base, _ = _packed(matrix)

    with pytest.raises(torch.linalg.LinAlgError):
        fused_cholesky.cholesky(packed, escapes, exp_base, torch.float32)
    with pytest.raises(torch.linalg.LinAlgError):
        fused_cholesky.cholesky_inverse(packed, escapes, exp_base, torch.float32)


@needs_metal
def test_escaped_groups_are_consumed():
    n = 64
    matrix = torch.diag(torch.tensor([1e-30, 1e30] + [1.0] * (n - 2)))
    packed, escapes, exp_base, decoded = _packed(matrix)
    assert escapes.shape[0] > 0, "fixture did not force an escaped group"

    expected = torch.linalg.cholesky(decoded.float())
    actual = fused_cholesky.cholesky(packed, escapes, exp_base, torch.float32)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-4)


def test_nf57_uses_cpu_fallback():
    n = 64
    matrix = _spd(n, torch.float64)
    packed, escapes, exp_base = nf57.encode(matrix)
    expected = torch.linalg.cholesky(matrix)

    actual = fused_cholesky.cholesky(packed, escapes, exp_base, torch.float64)
    assert actual.dtype is torch.float64
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def test_fallback_without_metal(monkeypatch):
    n = 64
    matrix = _spd(n, torch.float32)
    packed, escapes, exp_base = nf28.encode(matrix)
    expected = torch.linalg.cholesky(matrix)

    monkeypatch.setattr(fused_cholesky, "_metal", lambda: None)
    actual = fused_cholesky.cholesky(packed, escapes, exp_base, torch.float32)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-4)


def test_rejects_unknown_dtype():
    matrix = _spd(64, torch.float32)
    packed, escapes, exp_base = nf28.encode(matrix)
    with pytest.raises(TypeError):
        fused_cholesky.cholesky(packed, escapes, exp_base, torch.float16)
