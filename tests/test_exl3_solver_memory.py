# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak-scratch bounds and full-plane parity for EXL3 held-out scoring."""

from __future__ import annotations

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from gptqmodel.quantization.exl3_solver import (
    BestOf,
    LDLQSolverConfig,
    choose_exl3_solver,
    held_out_error,
)


_MIB = 1 << 20
# One 64 MiB FP64 tile plus the source-dtype difference and product planes.
_PEAK_LIMIT_BYTES = 192 * _MIB

_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator unavailable"),
    ),
]

_SCRATCH_SHAPES = [(4096, 4096), (4096, 14336), (8192, 1024)]


def _cpu_peak(fn):
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as profiler:
        result = fn()
    events = [event for event in profiler.events() if event.self_cpu_memory_usage != 0]
    events.sort(key=lambda event: (event.time_range.start, event.time_range.end))
    live = 0
    peak = 0
    for event in events:
        live += event.self_cpu_memory_usage
        peak = max(peak, live)
    return peak, result


def _cuda_peak(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before, result


def _peak(device, fn):
    if str(device).startswith("cuda"):
        return _cuda_peak(fn)
    return _cpu_peak(fn)


def _inputs(rows, columns, device, dtype=torch.float32, seed=11):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    basis = torch.randn(rows, rows, generator=generator, dtype=torch.float32)
    hessian = (basis.T @ basis) / rows + torch.eye(rows, dtype=torch.float32)
    del basis
    weight = torch.randn(rows, columns, generator=generator, dtype=torch.float32)
    quantized = weight + 0.05 * torch.randn(rows, columns, generator=generator, dtype=torch.float32)
    return tuple(tensor.to(device=device, dtype=dtype) for tensor in (weight, quantized, hessian))


def _full_plane_error(weight, quantized, hessian):
    """Literal full-plane FP64 reference, independent of the tiled path."""

    hessian = hessian.to(torch.float64)
    delta = (weight.to(hessian.device) - quantized.to(hessian.device)).to(torch.float64)
    total = 0.0
    for block in delta.split(1024, dim=1):
        total += float(((hessian @ block) * block).sum())
    return total


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("shape", _SCRATCH_SHAPES)
def test_held_out_error_scratch_is_bounded(device, shape):
    weight, quantized, hessian = _inputs(*shape, device=device)
    peak, error = _peak(device, lambda: held_out_error(weight, quantized, hessian))
    assert error > 0.0
    assert peak <= _PEAK_LIMIT_BYTES, (
        f"held_out_error scratch {peak / _MIB:.1f} MiB exceeded {_PEAK_LIMIT_BYTES / _MIB:.1f} MiB"
    )


@pytest.mark.parametrize("device", _DEVICES)
def test_choose_exl3_solver_scratch_is_bounded(device):
    weight, quantized, total = _inputs(4096, 4096, device=device)
    held_out = total * 0.2
    solver = BestOf(LDLQSolverConfig(damping=0.01), LDLQSolverConfig(damping=0.1))
    peak, (winner, scores) = _peak(
        device,
        lambda: choose_exl3_solver(
            solver,
            weight=weight,
            total=total,
            held_out=held_out,
            solve=lambda candidate, fitted: quantized,
        ),
    )
    assert winner == solver.candidates[0]
    assert scores == [scores[0], scores[0]]
    assert peak <= _PEAK_LIMIT_BYTES, (
        f"choose_exl3_solver scratch {peak / _MIB:.1f} MiB exceeded {_PEAK_LIMIT_BYTES / _MIB:.1f} MiB"
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_held_out_error_matches_full_plane_oracle(device, dtype):
    weight, quantized, hessian = _inputs(192, 640, device=device, dtype=dtype, seed=7)
    expected = _full_plane_error(weight, quantized, hessian)
    assert held_out_error(weight, quantized, hessian) == pytest.approx(expected, rel=1e-12, abs=1e-9)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("shape", [(4096, 512), (4096, 4096)])
def test_tiled_held_out_error_matches_full_plane_oracle(device, shape):
    weight, quantized, hessian = _inputs(*shape, device=device, seed=7)
    expected = _full_plane_error(weight, quantized, hessian)
    assert held_out_error(weight, quantized, hessian) == pytest.approx(expected, rel=1e-12, abs=1e-9)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("shape", [(1024, 8192), (1024, 8193)])
def test_held_out_error_tile_boundary_matches_oracle(device, shape):
    # (1024, 8192) fills the 64 MiB FP64 budget exactly; (1024, 8193) takes
    # the tiled path by one column.
    weight, quantized, hessian = _inputs(*shape, device=device, seed=5)
    expected = _full_plane_error(weight, quantized, hessian)
    assert held_out_error(weight, quantized, hessian) == pytest.approx(expected, rel=1e-12, abs=1e-9)


@pytest.mark.parametrize("device", _DEVICES)
def test_choose_exl3_solver_winner_matches_full_plane_scores(device):
    weight, _, total = _inputs(4096, 512, device=device, seed=13)
    held_out = total * 0.25
    solver = BestOf(LDLQSolverConfig(damping=0.01), LDLQSolverConfig(damping=0.1))
    outputs = {}

    def solve(candidate, fitted):
        result = weight * (1.0 - candidate.damping * 0.1)
        outputs[candidate] = result
        return result

    winner, scores = choose_exl3_solver(solver, weight=weight, total=total, held_out=held_out, solve=solve)
    expected = [_full_plane_error(weight, outputs[candidate], held_out) for candidate in solver.candidates]
    assert scores == pytest.approx(expected, rel=1e-12, abs=1e-9)
    assert winner == solver.candidates[expected.index(min(expected))]


@pytest.mark.parametrize("shape", [(0, 4), (4, 0), (0, 0)])
def test_held_out_error_empty_dimensions_return_zero(shape):
    rows, columns = shape
    weight = torch.zeros(rows, columns)
    hessian = torch.zeros(rows, rows)
    assert held_out_error(weight, weight, hessian) == 0.0


def test_held_out_error_rejects_mismatched_shapes():
    weight = torch.zeros(8, 4)
    quantized = torch.zeros(8, 3)
    hessian = torch.eye(8)
    with pytest.raises(ValueError, match="equal 2-D tensors"):
        held_out_error(weight, quantized, hessian)
    with pytest.raises(ValueError, match="hessian must be"):
        held_out_error(weight, weight, torch.eye(4))
