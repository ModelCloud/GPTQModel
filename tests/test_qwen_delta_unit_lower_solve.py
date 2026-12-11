# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Triton unit lower-triangular solve used by the chunked gated delta rule."""

import importlib.util
import os
import pathlib
import subprocess
import sys

import pytest
import torch

from gptqmodel_torch.qwen_delta import torch_chunk_gated_delta_rule, unit_lower_solve


HAS_TRITON = importlib.util.find_spec("triton") is not None
NVIDIA = torch.cuda.is_available() and torch.version.hip is None
needs_triton_cuda = pytest.mark.skipif(not (HAS_TRITON and NVIDIA), reason="needs Triton and an NVIDIA CUDA device")


def _triton_ran(tensor):
    return type(tensor.grad_fn).__name__ == "_UnitLowerSolveBackward"


def _gdn_system(shape, chunk, device, key_dim=128):
    """A chunk-rule system: weighted key products times decay, with the identity on the diagonal."""
    keys = torch.nn.functional.normalize(torch.randn(*shape, chunk, key_dim, device=device), dim=-1)
    beta = torch.rand(*shape, chunk, device=device)
    cumulative = (-torch.rand(*shape, chunk, device=device) * 0.1).cumsum(-1)
    decay = (cumulative[..., :, None] - cumulative[..., None, :]).tril().exp()
    lower = (((keys * beta[..., None]) @ keys.transpose(-1, -2)) * decay).tril(-1)
    return lower + torch.eye(chunk, device=device)


def _relative(actual, expected):
    return ((actual.double() - expected.double()).norm() / expected.double().norm()).item()


@needs_triton_cuda
@pytest.mark.parametrize(
    "system_batch,rhs_batch,chunk,width",
    [
        ((2, 3, 5), (2, 3, 5), 64, 128),
        ((1, 4, 7), (1, 4, 7), 64, 96),  # rhs width is not a power of two
        ((3,), (3,), 64, 16),
        ((2, 3), (2, 3), 32, 200),  # several column blocks, partial last block
        ((2, 1, 4), (2, 3, 4), 16, 24),  # system broadcast over a batch dimension
    ],
)
def test_triton_unit_lower_solve_matches_float64(system_batch, rhs_batch, chunk, width):
    torch.manual_seed(0)
    system = _gdn_system(system_batch, chunk, "cuda")
    # Junk on the diagonal and above it must be ignored, as with unitriangular=True.
    system = (system + torch.randn_like(system).triu()).requires_grad_()
    rhs = torch.randn(*rhs_batch, chunk, width, device="cuda", requires_grad=True)
    grad = torch.randn(*rhs_batch, chunk, width, device="cuda")

    expected = torch.linalg.solve_triangular(system.double(), rhs.double(), upper=False, unitriangular=True)
    expected_grads = torch.autograd.grad(expected, (system, rhs), grad.double())
    actual = unit_lower_solve(system, rhs, solver="triton")
    actual_grads = torch.autograd.grad(actual, (system, rhs), grad)

    assert _triton_ran(actual)
    assert actual.dtype == torch.float32 and actual.shape == expected.shape
    assert _relative(actual, expected) < 1e-6
    for got, want in zip(actual_grads, expected_grads):
        assert got.shape == want.shape and got.dtype == torch.float32
        assert _relative(got, want) < 1e-5
    # The gradient of a unit lower system lives in the strict lower triangle only.
    assert actual_grads[0].triu().abs().max().item() == 0.0


@needs_triton_cuda
def test_auto_solver_dispatches_by_operand():
    torch.manual_seed(1)
    rhs = torch.randn(2, 64, 40, device="cuda", requires_grad=True)
    system = _gdn_system((2,), 64, "cuda")
    auto = unit_lower_solve(system, rhs)
    assert _triton_ran(auto)
    torch.testing.assert_close(auto, unit_lower_solve(system, rhs, solver="triton"), rtol=0, atol=0)

    # Ineligible operands keep the torch solve under "auto" and are rejected under "triton".
    cases = [
        (_gdn_system((2,), 8, "cuda"), torch.randn(2, 8, 40, device="cuda")),  # chunk < 16
        (_gdn_system((2,), 48, "cuda"), torch.randn(2, 48, 40, device="cuda")),  # not a power of two
        (_gdn_system((2,), 64, "cuda").double(), torch.randn(2, 64, 40, device="cuda", dtype=torch.float64)),
    ]
    for system, rhs in cases:
        rhs.requires_grad_()
        expected = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
        actual = unit_lower_solve(system, rhs)
        assert not _triton_ran(actual)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with pytest.raises(ValueError, match="unit_lower_solve needs"):
            unit_lower_solve(system, rhs, solver="triton")

    forced = unit_lower_solve(system, rhs, solver="torch")
    assert not _triton_ran(forced)


@needs_triton_cuda
def test_triton_unit_lower_solve_empty_operands():
    system = _gdn_system((3,), 32, "cuda").requires_grad_()
    rhs = torch.randn(3, 32, 0, device="cuda", requires_grad=True)
    out = unit_lower_solve(system, rhs, solver="triton")
    assert out.shape == (3, 32, 0)
    grads = torch.autograd.grad(out.sum(), (system, rhs))
    assert grads[0].shape == system.shape and grads[0].abs().max().item() == 0.0
    assert grads[1].shape == rhs.shape

    empty = unit_lower_solve(torch.empty(0, 32, 32, device="cuda"), torch.empty(0, 32, 8, device="cuda"), "triton")
    assert empty.shape == (0, 32, 8)


def test_cpu_auto_solver_is_torch_and_rejects_unknown_solver():
    torch.manual_seed(2)
    system = _gdn_system((2,), 16, "cpu")
    rhs = torch.randn(2, 16, 5)
    expected = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
    torch.testing.assert_close(unit_lower_solve(system, rhs), expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match="solver must be one of"):
        unit_lower_solve(system, rhs, solver="cublas")
    if HAS_TRITON:
        with pytest.raises(ValueError, match="unit_lower_solve needs"):
            unit_lower_solve(system, rhs, solver="triton")


def _float64_delta_recurrence(q, k, v, g, beta, initial):
    """Token-by-token gated delta rule in float64 (independent of the chunked form)."""
    state, outputs = initial.double().clone(), []
    for i in range(q.size(1)):
        key, query = k[:, i].double(), q[:, i].double()
        key = key / (key.square().sum(-1, keepdim=True) + 1e-6).sqrt()
        query = query / (query.square().sum(-1, keepdim=True) + 1e-6).sqrt() * query.size(-1) ** -0.5
        state = state * g[:, i].double().exp()[..., None, None]
        residual = beta[:, i].double()[..., None] * (v[:, i].double() - torch.einsum("bhk,bhkv->bhv", key, state))
        state = state + torch.einsum("bhk,bhv->bhkv", key, residual)
        outputs.append(torch.einsum("bhk,bhkv->bhv", query, state))
    return torch.stack(outputs, 1), state


@needs_triton_cuda
@pytest.mark.parametrize("length,chunk_size", [(100, 64), (40, 16), (64, 32)])
def test_chunk_gated_delta_rule_triton_matches_torch(length, chunk_size):
    torch.manual_seed(3)
    batch, heads, key_dim, value_dim = 2, 3, 32, 24
    inputs = [
        torch.randn(batch, length, heads, key_dim, device="cuda"),
        torch.randn(batch, length, heads, key_dim, device="cuda"),
        torch.randn(batch, length, heads, value_dim, device="cuda"),
        -torch.rand(batch, length, heads, device="cuda") * 0.5,
        torch.rand(batch, length, heads, device="cuda"),
        torch.randn(batch, heads, key_dim, value_dim, device="cuda") / 4,
    ]
    inputs = [x.requires_grad_() for x in inputs]
    q, k, v, g, beta, initial = inputs
    grad_out = torch.randn(batch, length, heads, value_dim, device="cuda")
    grad_state = torch.randn(batch, heads, key_dim, value_dim, device="cuda")

    results = {}
    for solver in ("triton", "torch", "auto"):
        out, state = torch_chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            chunk_size=chunk_size,
            initial_state=initial,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            triangular_solver=solver,
        )
        grads = torch.autograd.grad((out, state), inputs, (grad_out, grad_state))
        results[solver] = (out, state, grads)

    expected_out, expected_state = _float64_delta_recurrence(q, k, v, g, beta, initial)
    triton_out, triton_state, triton_grads = results["triton"]
    torch_out, torch_state, torch_grads = results["torch"]
    assert _relative(triton_out, expected_out) < 1e-5
    assert _relative(triton_state, expected_state) < 1e-5
    torch.testing.assert_close(triton_out, torch_out, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(triton_state, torch_state, rtol=1e-5, atol=1e-6)
    for name, got, want in zip(("q", "k", "v", "g", "beta", "initial"), triton_grads, torch_grads):
        assert _relative(got, want) < 1e-5, name
    # "auto" takes the Triton path for these FP32 CUDA operands.
    auto_out, auto_state, auto_grads = results["auto"]
    torch.testing.assert_close(auto_out, triton_out, rtol=0, atol=0)
    torch.testing.assert_close(auto_state, triton_state, rtol=0, atol=0)
    for got, want in zip(auto_grads, triton_grads):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_missing_triton_falls_back_to_torch():
    """With ``triton`` unimportable, "auto" solves with Torch and "triton" fails clearly."""
    script = """
import sys
sys.modules["triton"] = None  # make `import triton` raise ImportError
import torch
from gptqmodel_torch.qwen_delta import unit_lower_solve, torch_chunk_gated_delta_rule
device = "cuda" if torch.cuda.is_available() and torch.version.hip is None else "cpu"
system = torch.eye(32, device=device) + torch.randn(2, 32, 32, device=device).tril(-1) / 8
rhs = torch.randn(2, 32, 8, device=device)
expected = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
assert torch.equal(unit_lower_solve(system, rhs), expected)
try:
    unit_lower_solve(system, rhs, solver="triton")
except RuntimeError as error:
    assert "needs the triton package" in str(error)
else:
    raise AssertionError("solver='triton' should fail without triton")
q, k = torch.randn(2, 2, 40, 2, 8, device=device)
out, _ = torch_chunk_gated_delta_rule(
    q, k, torch.randn(2, 40, 2, 4, device=device), -torch.rand(2, 40, 2, device=device),
    torch.rand(2, 40, 2, device=device), chunk_size=32, use_qk_l2norm_in_kernel=True,
)
assert torch.isfinite(out).all()
assert "gptqmodel_torch.unit_lower_solve_triton" not in sys.modules
print("ok")
"""
    root = str(pathlib.Path(__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": root}
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")
