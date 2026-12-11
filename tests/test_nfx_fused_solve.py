# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fused NFX decode + solve/inverse on Metal."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_nfx import fused_solve, nf12, nf28, nf57


def _metal_ready() -> bool:
    try:
        import mlx.core as mx
    except ImportError:
        return False
    try:
        return bool(mx.metal.is_available()) and torch.backends.mps.is_available()
    except Exception:
        return False


needs_metal = pytest.mark.skipif(not _metal_ready(), reason="needs MLX Metal and MPS")


def _system(n, seed=0):
    torch.manual_seed(seed)
    return torch.randn(n, n)


def _spd(n, seed=0):
    torch.manual_seed(seed)
    a = torch.randn(n, n, dtype=torch.float64)
    return (a @ a.mT + torch.eye(n, dtype=torch.float64)).float()


def _encode(dtype, matrix):
    if dtype is torch.bfloat16:
        return nf12.codec.encode(matrix.bfloat16())
    if dtype is torch.float32:
        return nf28.encode(matrix.float())
    return nf57.encode(matrix.double())


def _relative(actual, expected):
    actual = actual.double()
    expected = expected.double()
    return ((actual - expected).norm() / expected.norm()).item()


@needs_metal
@pytest.mark.parametrize("n", [64, 96, 128])
def test_nf28_solve_matches_decode_then_torch_and_float64(n):
    dtype = torch.float32
    system = _spd(n, seed=n)
    packed, escapes, exp_base = _encode(dtype, system)
    rhs = torch.randn(n, 7, dtype=dtype)

    fused = fused_solve.solve(packed, escapes, exp_base, rhs)
    decoded = nf28.decode(packed, escapes, exp_base, n=n, k=n)
    reference = torch.linalg.solve(decoded, rhs)
    oracle = torch.linalg.solve(decoded.double(), rhs.double())

    assert fused.dtype is dtype
    assert fused.shape == rhs.shape
    assert _relative(fused, reference) < 1e-5
    assert _relative(fused, oracle) < 1e-5


@needs_metal
@pytest.mark.parametrize("n", [64, 96, 128])
def test_nf28_inv_matches_decode_then_torch_and_float64(n):
    system = _spd(n, seed=n)
    packed, escapes, exp_base = _encode(torch.float32, system)
    fused = fused_solve.inv(packed, escapes, exp_base, torch.float32)
    decoded = nf28.decode(packed, escapes, exp_base, n=n, k=n)
    reference = torch.linalg.inv(decoded)
    oracle = torch.linalg.inv(decoded.double())

    assert fused.dtype is torch.float32
    assert fused.shape == (n, n)
    assert _relative(fused, reference) < 1e-5
    assert _relative(fused, oracle) < 1e-5


@needs_metal
@pytest.mark.parametrize("n", [64, 128])
def test_nf12_solve_and_inv_match_float64_oracle(n):
    system = _system(n, seed=n + 1)
    packed, escapes, exp_base = _encode(torch.bfloat16, system)
    rhs = torch.randn(n, 5, dtype=torch.bfloat16)

    fused = fused_solve.solve(packed, escapes, exp_base, rhs)
    decoded = nf12.codec.decode(packed, escapes, exp_base, n=n, k=n)
    reference = torch.linalg.solve(decoded.float(), rhs.float()).bfloat16()
    oracle = torch.linalg.solve(decoded.double(), rhs.double())

    assert fused.dtype is torch.bfloat16
    assert fused.shape == rhs.shape
    assert _relative(fused, reference) < 2e-3
    assert _relative(fused, oracle) < 2e-3

    inverse = fused_solve.inv(packed, escapes, exp_base, torch.bfloat16)
    inv_oracle = torch.linalg.inv(decoded.double())
    assert inverse.dtype is torch.bfloat16
    assert inverse.shape == (n, n)
    assert _relative(inverse, inv_oracle) < 2e-3


@needs_metal
@pytest.mark.parametrize("n", [64, 128])
def test_left_false_solve_matches_transposed_system(n):
    system = _spd(n, seed=n + 2)
    packed, escapes, exp_base = _encode(torch.float32, system)
    rhs = torch.randn(9, n)  # X A = B, so B is [m, n]

    fused = fused_solve.solve(packed, escapes, exp_base, rhs, left=False)
    decoded = nf28.decode(packed, escapes, exp_base, n=n, k=n)
    reference = torch.linalg.solve(decoded.mT, rhs.mT).mT

    assert fused.shape == rhs.shape
    assert _relative(fused, reference) < 1e-5


@needs_metal
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_solve_handles_escaped_groups(dtype):
    n = 64
    system = _system(n, seed=11)
    system[0, n - 1] = 1e-30
    packed, escapes, exp_base = _encode(dtype, system)
    assert escapes.shape[0] > 0, "fixture did not force an escaped group"
    rhs = torch.randn(n, 4)
    if dtype is torch.bfloat16:
        rhs = rhs.bfloat16()

    fused = fused_solve.solve(packed, escapes, exp_base, rhs)
    if dtype is torch.bfloat16:
        decoded = nf12.codec.decode(packed, escapes, exp_base, n=n, k=n)
    else:
        decoded = nf28.decode(packed, escapes, exp_base, n=n, k=n)
    oracle = torch.linalg.solve(decoded.double(), rhs.double())
    assert _relative(fused, oracle) < (2e-3 if dtype is torch.bfloat16 else 1e-4)


@needs_metal
def test_singular_system_reports_info():
    n = 64
    system = torch.zeros(n, n)
    packed, escapes, exp_base = nf28.encode(system)
    rhs = torch.ones(n, 4)
    with pytest.raises(torch.linalg.LinAlgError, match="singular"):
        fused_solve.solve(packed, escapes, exp_base, rhs)
    with pytest.raises(torch.linalg.LinAlgError, match="singular"):
        fused_solve.inv(packed, escapes, exp_base, torch.float32)


@needs_metal
def test_fused_path_never_calls_python_decode(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("the fused path called the dense Python decoder")

    monkeypatch.setattr("gptqmodel_nfx.decode", fail)
    monkeypatch.setattr("gptqmodel_nfx.nf28.decode", fail)
    monkeypatch.setattr("gptqmodel_nfx.nf12.codec.decode", fail)
    monkeypatch.setattr(fused_solve, "_DECODE_CALLS", 0)

    for n in (64, 128):
        system = _system(n, seed=n + 3)
        packed, escapes, exp_base = nf28.encode(system)
        rhs = torch.randn(n, 3)
        fused_solve.solve(packed, escapes, exp_base, rhs)
        fused_solve.inv(packed, escapes, exp_base, torch.float32)

    n = 64
    system = _system(n, seed=9)
    packed, escapes, exp_base = nf12.codec.encode(system.bfloat16())
    fused_solve.solve(packed, escapes, exp_base, torch.randn(n, 3).bfloat16())
    fused_solve.inv(packed, escapes, exp_base, torch.bfloat16)
    assert fused_solve.decode_calls() == 0


def test_nf57_falls_back_to_cpu_torch():
    n = 16
    torch.manual_seed(0)
    system = torch.randn(n, n, dtype=torch.float64)
    packed, escapes, exp_base = nf57.encode(system)
    rhs = torch.randn(n, 3, dtype=torch.float64)

    inverse = fused_solve.inv(packed, escapes, exp_base, torch.float64)
    solved = fused_solve.solve(packed, escapes, exp_base, rhs)
    assert inverse.dtype is torch.float64
    assert torch.allclose(inverse, torch.linalg.inv(system), rtol=0, atol=0)
    assert torch.allclose(solved, torch.linalg.solve(system, rhs), rtol=0, atol=0)


def test_without_metal_falls_back_to_decode_and_torch(monkeypatch):
    n = 64
    torch.manual_seed(0)
    system = torch.randn(n, n)
    packed, escapes, exp = nf28.encode(system)
    rhs = torch.randn(n, 3)
    monkeypatch.setattr(fused_solve, "_metal_available", lambda: False)
    monkeypatch.setattr(fused_solve, "_DECODE_CALLS", 0)

    actual = fused_solve.solve(packed.cpu(), escapes.cpu(), exp - 0, rhs.cpu())
    inverse = fused_solve.inv(packed.cpu(), escapes.cpu(), exp - 0, torch.float32)
    assert torch.allclose(actual, torch.linalg.solve(system, rhs), rtol=0, atol=1e-6)
    assert torch.allclose(inverse, torch.linalg.inv(system), rtol=0, atol=1e-6)
    assert fused_solve.decode_calls() == 2


def test_import_is_safe_without_mlx():
    root = Path(__file__).resolve().parents[1]
    code = r"""
import importlib.abc
import sys

class BlockMlx(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "mlx" or fullname.startswith("mlx."):
            raise ImportError("mlx is intentionally unavailable")
        return None

sys.meta_path.insert(0, BlockMlx())
import gptqmodel_nfx.fused_solve as fs
assert fs._mlx() is None
assert fs._metal_available() is False
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run([sys.executable, "-c", code], check=True, env=env, capture_output=True, text=True)
