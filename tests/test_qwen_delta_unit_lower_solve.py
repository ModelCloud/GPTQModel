# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Triton unit lower-triangular solve used by the chunked gated delta rule."""

import functools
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
ACCELERATOR = torch.cuda.is_available()
needs_triton_cuda = pytest.mark.skipif(not (HAS_TRITON and NVIDIA), reason="needs Triton and an NVIDIA CUDA device")
needs_accelerator = pytest.mark.skipif(not ACCELERATOR, reason="needs a CUDA or ROCm device")


@functools.cache
def _native():
    """Return the compiled solve module, or None when it cannot be built here."""

    if not ACCELERATOR:
        return None
    from gptqmodel_torch import unit_lower_solve_cuda

    return unit_lower_solve_cuda if unit_lower_solve_cuda.unit_lower_solve_available() else None


def _require_native():
    module = _native()
    if module is None:
        pytest.skip("compiled unit lower solve extension unavailable")
    return module


def _triton_ran(tensor):
    return type(tensor.grad_fn).__name__ == "_UnitLowerSolveBackward"


def _native_ran(tensor):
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
    # "auto" prefers the compiled kernel and falls back to Triton only when it
    # cannot be built on this host.
    if _native() is not None:
        assert _native_ran(auto)
        torch.testing.assert_close(auto, unit_lower_solve(system, rhs, solver="cuda"), rtol=0, atol=0)
    else:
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
    # "auto" prefers the compiled kernel, so it agrees with the Triton path
    # numerically rather than bit for bit.
    auto_out, auto_state, auto_grads = results["auto"]
    torch.testing.assert_close(auto_out, triton_out, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(auto_state, triton_state, rtol=1e-6, atol=1e-7)
    for name, got, want in zip(("q", "k", "v", "g", "beta", "initial"), auto_grads, triton_grads):
        assert _relative(got, want) < 1e-5, name


def test_missing_triton_falls_back_to_torch():
    """With ``triton`` unimportable, "auto" solves with Torch and "triton" fails clearly."""
    script = """
import sys
sys.modules["triton"] = None  # make `import triton` raise ImportError
sys.modules["gptqmodel_torch.unit_lower_solve_cuda"] = None  # and the compiled kernel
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


@needs_accelerator
@pytest.mark.parametrize(
    "batch,chunk,width",
    [
        ((2, 3, 5), 64, 128),
        ((1, 4, 7), 64, 96),  # rhs width is not a power of two
        ((3,), 64, 16),
        ((2, 3), 32, 200),  # several column tiles and a partial last tile
        ((2,), 16, 5),  # rhs width is not a multiple of four: no aligned float4 row loads
        ((2,), 32, 7),  # odd width keeps every row 4-byte but not 16-byte aligned
        ((2, 1, 4), 16, 24),
        ((2,), 64, 300),  # wider than one launch tile on NVIDIA
        ((2,), 32, 600),  # wider than one launch tile on both vendors
    ],
)
def test_cuda_unit_lower_solve_matches_float64(batch, chunk, width):
    _require_native()
    torch.manual_seed(0)
    system = _gdn_system(batch, chunk, "cuda")
    # Junk on the diagonal and above it must be ignored, as with unitriangular=True.
    system = (system + torch.randn_like(system).triu()).requires_grad_()
    rhs = torch.randn(*batch, chunk, width, device="cuda", requires_grad=True)
    grad = torch.randn(*batch, chunk, width, device="cuda")

    expected = torch.linalg.solve_triangular(system.double(), rhs.double(), upper=False, unitriangular=True)
    expected_grads = torch.autograd.grad(expected, (system, rhs), grad.double())
    actual = unit_lower_solve(system, rhs, solver="cuda")
    actual_grads = torch.autograd.grad(actual, (system, rhs), grad)

    assert _native_ran(actual)
    assert actual.dtype == torch.float32 and actual.shape == expected.shape
    assert _relative(actual, expected) < 1e-6
    for got, want in zip(actual_grads, expected_grads):
        assert got.shape == want.shape and got.dtype == torch.float32
        assert _relative(got, want) < 1e-5
    # The gradient of a unit lower system lives in the strict lower triangle only.
    assert actual_grads[0].triu().abs().max().item() == 0.0


@needs_accelerator
def test_cuda_solver_accepts_non_contiguous_operands():
    _require_native()
    torch.manual_seed(4)
    system = _gdn_system((2, 3), 32, "cuda")
    wide_system = torch.zeros(2, 3, 32, 64, device="cuda")
    wide_system[..., :32] = system
    system_view = wide_system[..., :32]
    wide_rhs = torch.randn(2, 3, 32, 128, device="cuda")
    rhs = wide_rhs[..., :64]
    assert not rhs.is_contiguous() and not system_view.is_contiguous()

    expected = torch.linalg.solve_triangular(system_view, rhs, upper=False, unitriangular=True)
    torch.testing.assert_close(unit_lower_solve(system_view, rhs, solver="cuda"), expected, rtol=1e-6, atol=1e-7)


@needs_accelerator
def test_cuda_solver_rejects_ineligible_operands():
    module = _require_native()
    torch.manual_seed(5)
    for chunk in (8, 48, 128):
        system = _gdn_system((2,), chunk, "cuda")
        rhs = torch.randn(2, chunk, 40, device="cuda")
        expected = torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)
        actual = unit_lower_solve(system.clone(), rhs.clone())
        assert not _native_ran(actual)
        if chunk in (8, 48):
            # No accelerator kernel serves these sizes, so "auto" is the Torch solve.
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            # Chunk 128 is a power of two, so Triton serves it.
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
        with pytest.raises(RuntimeError, match="solver='cuda'"):
            unit_lower_solve(system.clone(), rhs.clone(), solver="cuda")

    # FP64 operands and broadcast batch dimensions are not served by the kernel.
    fp64_system = _gdn_system((1, 4), 64, "cuda").double()
    fp64_rhs = torch.randn(1, 4, 64, 8, device="cuda", dtype=torch.float64)
    assert not module.unit_lower_solve_supported(fp64_system, fp64_rhs)
    with pytest.raises(RuntimeError, match="solver='cuda'"):
        unit_lower_solve(fp64_system.clone(), fp64_rhs.clone(), solver="cuda")

    broadcast_system = _gdn_system((1, 4), 16, "cuda")
    broadcast_rhs = torch.randn(2, 4, 16, 8, device="cuda")
    assert not module.unit_lower_solve_supported(broadcast_system, broadcast_rhs)


def test_cuda_solver_rejects_cpu_operands():
    cpu_system = _gdn_system((1, 4), 16, "cpu")
    cpu_rhs = torch.randn(1, 4, 16, 5)
    with pytest.raises(RuntimeError, match="solver='cuda'"):
        unit_lower_solve(cpu_system, cpu_rhs, solver="cuda")


@needs_accelerator
def test_cuda_unit_lower_solve_empty_operands():
    _require_native()
    system = _gdn_system((3,), 32, "cuda").requires_grad_()
    rhs = torch.randn(3, 32, 0, device="cuda", requires_grad=True)
    out = unit_lower_solve(system.clone(), rhs.clone(), solver="cuda")
    assert out.shape == (3, 32, 0)
    grads = torch.autograd.grad(out.sum(), (system, rhs))
    assert grads[0].shape == system.shape and grads[0].abs().max().item() == 0.0
    assert grads[1].shape == rhs.shape

    empty = unit_lower_solve(
        torch.empty(0, 32, 32, device="cuda"), torch.empty(0, 32, 8, device="cuda"), solver="cuda"
    )
    assert empty.shape == (0, 32, 8)


@needs_accelerator
def test_auto_prefers_the_compiled_solver():
    if _native() is None:
        pytest.skip("compiled unit lower solve extension unavailable")
    torch.manual_seed(6)
    system = _gdn_system((3,), 64, "cuda")
    rhs = torch.randn(3, 64, 32, device="cuda", requires_grad=True)
    auto = unit_lower_solve(system.clone(), rhs)
    assert _native_ran(auto)
    torch.testing.assert_close(auto, unit_lower_solve(system.clone(), rhs, solver="cuda"), rtol=0, atol=0)


@needs_accelerator
@pytest.mark.parametrize("length,chunk_size", [(100, 64), (40, 16), (64, 32)])
def test_chunk_gated_delta_rule_cuda_matches_torch(length, chunk_size):
    _require_native()
    torch.manual_seed(7)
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
    for solver in ("cuda", "torch", "auto"):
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
        results[solver] = (out, state, torch.autograd.grad((out, state), inputs, (grad_out, grad_state)))

    cuda_out, cuda_state, cuda_grads = results["cuda"]
    torch_out, torch_state, torch_grads = results["torch"]
    torch.testing.assert_close(cuda_out, torch_out, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(cuda_state, torch_state, rtol=1e-5, atol=1e-6)
    for name, got, want in zip(("q", "k", "v", "g", "beta", "initial"), cuda_grads, torch_grads):
        assert _relative(got, want) < 1e-5, name
    # "auto" takes the compiled path for these FP32 accelerator operands.
    auto_out, auto_state, auto_grads = results["auto"]
    torch.testing.assert_close(auto_out, cuda_out, rtol=0, atol=0)
    torch.testing.assert_close(auto_state, cuda_state, rtol=0, atol=0)
    for got, want in zip(auto_grads, cuda_grads):
        torch.testing.assert_close(got, want, rtol=0, atol=0)
