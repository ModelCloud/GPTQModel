# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Peak-scratch regressions for the gated-delta unit-lower solve paths.

The chunked gated-delta prefill used to allocate non-contiguous block views,
which made the native solve and the matmuls copy their operands again, and the
solve wrapper materialised the identity matrix and unused gradients.  These
tests bound the transient CUDA allocations while keeping the forward, backward
and dtype behaviour intact.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel_torch.qwen_delta import torch_chunk_gated_delta_rule, unit_lower_solve
from tests.accelerator_gates import requires_nvidia_cuda


pytestmark = pytest.mark.skipif(
    not requires_nvidia_cuda(),
    reason="gated-delta scratch regression requires an NVIDIA CUDA device",
)


def _peak_mib(fn) -> float:
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / 2**20


def _prefill_inputs(dtype=torch.float32):
    generator = torch.Generator(device="cuda").manual_seed(0)
    batch, heads, length, key_dim, value_dim = 1, 16, 2048, 128, 128
    q = torch.randn(batch, length, heads, key_dim, dtype=dtype, device="cuda", generator=generator)
    k = torch.randn(batch, length, heads, key_dim, dtype=dtype, device="cuda", generator=generator)
    v = torch.randn(batch, length, heads, value_dim, dtype=dtype, device="cuda", generator=generator)
    g = -torch.rand(batch, length, heads, device="cuda", generator=generator) * 0.1
    beta = torch.rand(batch, length, heads, device="cuda", generator=generator)
    return q, k, v, g, beta


def test_chunk_prefill_scratch_is_bounded():
    q, k, v, g, beta = _prefill_inputs()

    def run():
        with torch.no_grad():
            return torch_chunk_gated_delta_rule(
                q, k, v, g, beta, chunk_size=64, output_final_state=True,
                use_qk_l2norm_in_kernel=True, triangular_solver="cuda",
            )

    peak = _peak_mib(run)
    # Base kept strided blocks, a second contiguous copy for each solve rhs, a
    # full identity tensor and a concatenated output beside its block list:
    # 170.5 MiB on SM89 and 172.5 MiB on SM120.  The bounded path holds
    # 100.5 MiB on SM89 and 124.4 MiB on SM120, where cuBLAS keeps a 32 MiB
    # workspace.
    assert peak < 140.0, f"chunked gated-delta prefill retained scratch: {peak:.1f} MiB"

    out, state = run()
    with torch.no_grad():
        expected_out, expected_state = torch_chunk_gated_delta_rule(
            q, k, v, g, beta, chunk_size=64, output_final_state=True,
            use_qk_l2norm_in_kernel=True, triangular_solver="torch",
        )
    assert out.dtype == q.dtype
    torch.testing.assert_close(out, expected_out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(state, expected_state, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_chunk_inference_path_matches_differentiable_path(dtype):
    gen = torch.Generator(device="cuda").manual_seed(3)
    batch, heads, length, key_dim, value_dim = 2, 3, 100, 16, 12
    q = torch.randn(batch, length, heads, key_dim, dtype=dtype, device="cuda", generator=gen)
    k = torch.randn(batch, length, heads, key_dim, dtype=dtype, device="cuda", generator=gen)
    v = torch.randn(batch, length, heads, value_dim, dtype=dtype, device="cuda", generator=gen)
    g = -torch.rand(batch, length, heads, device="cuda", generator=gen) * 0.1
    beta = torch.rand(batch, length, heads, device="cuda", generator=gen)
    initial = torch.randn(batch, heads, key_dim, value_dim, device="cuda", generator=gen) / 4

    with torch.no_grad():
        expected_out, expected_state = torch_chunk_gated_delta_rule(
            q, k, v, g, beta, chunk_size=64, initial_state=initial,
            output_final_state=True, use_qk_l2norm_in_kernel=True,
            triangular_solver="cuda",
        )
        # A second inference pass must be bitwise deterministic and release its
        # scratch before returning.
        before = torch.cuda.memory_allocated()
        out, state = torch_chunk_gated_delta_rule(
            q, k, v, g, beta, chunk_size=64, initial_state=initial,
            output_final_state=True, use_qk_l2norm_in_kernel=True,
            triangular_solver="cuda",
        )
        torch.cuda.synchronize()
        after = torch.cuda.memory_allocated()
    assert torch.equal(out, expected_out) and torch.equal(state, expected_state)
    assert out.dtype == dtype and state.dtype == torch.float32
    # Only the returned tensors remain; no per-call scratch is retained.
    assert after - before <= out.nbytes + state.nbytes + 4096


@pytest.mark.parametrize("requires", ["value", "g"])
def test_chunk_single_operand_gradient(requires):
    """In-place inference operands stay differentiable when only one input needs grad."""
    gen = torch.Generator(device="cuda").manual_seed(6)
    batch, heads, length, key_dim, value_dim = 1, 2, 40, 8, 6
    tensors = {
        "query": torch.randn(batch, length, heads, key_dim, device="cuda", generator=gen),
        "key": torch.randn(batch, length, heads, key_dim, device="cuda", generator=gen),
        "value": torch.randn(batch, length, heads, value_dim, device="cuda", generator=gen),
        "g": -torch.rand(batch, length, heads, device="cuda", generator=gen) * 0.1,
        "beta": torch.rand(batch, length, heads, device="cuda", generator=gen) * 0.1,
        "initial_state": torch.randn(batch, heads, key_dim, value_dim, device="cuda", generator=gen) / 4,
    }

    def grads(solver):
        args = {name: value.clone().requires_grad_(name == requires) for name, value in tensors.items()}
        out, state = torch_chunk_gated_delta_rule(
            args["query"], args["key"], args["value"], args["g"], args["beta"],
            chunk_size=16, initial_state=args["initial_state"], output_final_state=True,
            use_qk_l2norm_in_kernel=True, triangular_solver=solver,
        )
        grad = torch.autograd.grad(out.sum() + state.sum(), args[requires])[0]
        return out.detach(), state.detach(), grad

    expected_out, expected_state, expected_grad = grads("torch")
    actual_out, actual_state, actual_grad = grads("cuda")
    torch.testing.assert_close(actual_out, expected_out, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(actual_state, expected_state, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-4, atol=1e-4)


def test_unit_lower_solve_one_sided_backward_does_not_allocate_unused_gradient():
    systems, chunk, width = 2048, 64, 64
    gen = torch.Generator(device="cuda").manual_seed(4)
    system = torch.randn(systems, chunk, chunk, device="cuda", generator=gen)
    rhs = torch.randn(systems, chunk, width, device="cuda", generator=gen, requires_grad=True)
    solution = unit_lower_solve(system, rhs)
    grad_out = torch.randn_like(solution)

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    torch.autograd.grad(solution, rhs, grad_out, retain_graph=True)
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - baseline) / 2**20
    # Back substitution allocates one rhs-sized gradient (32 MiB).  Computing
    # dL = -strict_lower(dB X^T) would add a system-sized 32 MiB gradient.
    assert peak < 48.0, f"one-sided backward materialised an unused system gradient: {peak:.1f} MiB"


def test_unit_lower_solve_one_sided_gradients_match_float64_oracle():
    torch.manual_seed(5)
    chunk, width = 32, 17
    lower = torch.randn(3, chunk, chunk, device="cuda") * 0.1
    system = lower.tril(-1)
    rhs = torch.randn(3, chunk, width, device="cuda")
    grad = torch.randn(3, chunk, width, device="cuda")

    ref_system = system.double().requires_grad_()
    ref_rhs = rhs.double().requires_grad_()
    ref_out = torch.linalg.solve_triangular(
        ref_system, ref_rhs, upper=False, unitriangular=True
    )
    ref_system_grad, ref_rhs_grad = torch.autograd.grad(ref_out, (ref_system, ref_rhs), grad.double())

    system_grad_only = system.clone().requires_grad_()
    out = unit_lower_solve(system_grad_only, rhs)
    (got_system,) = torch.autograd.grad(out, system_grad_only, grad)
    rhs_grad_only = rhs.clone().requires_grad_()
    out = unit_lower_solve(system, rhs_grad_only)
    (got_rhs,) = torch.autograd.grad(out, rhs_grad_only, grad)

    torch.testing.assert_close(got_system.double(), ref_system_grad, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(got_rhs.double(), ref_rhs_grad, rtol=1e-5, atol=1e-6)
    assert got_system.triu().abs().max().item() == 0.0


def test_unit_lower_solve_empty_rhs_backward_allocates_only_the_zero_gradient():
    systems, chunk = 512, 64
    system = torch.randn(systems, chunk, chunk, device="cuda", requires_grad=True)
    rhs = torch.randn(systems, chunk, 0, device="cuda", requires_grad=True)
    out = unit_lower_solve(system, rhs)
    assert out.shape == (systems, chunk, 0)

    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    system_grad, rhs_grad = torch.autograd.grad(out.sum(), (system, rhs))
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - baseline) / 2**20
    # Only the 8 MiB system gradient is required.  The previous native path
    # allocated an empty output tensor and then a second zeros_like buffer.
    assert peak < 12.0, f"empty-rhs backward allocated duplicate system scratch: {peak:.1f} MiB"
    assert system_grad.shape == system.shape and system_grad.abs().max().item() == 0.0
    assert rhs_grad.shape == rhs.shape
