# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""QuantEase bounded-scratch regressions and numerical parity guards."""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from gptqmodel import OffloadConfig
from gptqmodel.quantization import quantease
from gptqmodel.quantization.config import QuantEaseConfig
from gptqmodel.quantization.quantease import (
    QuantEase,
    QuantEaseGrid,
    quantease_objective,
    quantease_solve,
)
from gptqmodel.quantization.quantizer import _replace_zero_scale
from tests.memory_measurement import MIB, measure_peak_memory


REPO_ROOT = Path(__file__).resolve().parents[1]


def _run_peak_script(script: str) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
    )
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    return int(lines[-1])


def _broadcast_rows(value, rows, dtype):
    value = value.to(dtype=dtype)
    if value.numel() == 1:
        return value.reshape(1).expand(rows)
    return value.reshape(rows)


def _full_plane_solve(weight, hessian, grids, *, rounds, relax_projection, dead_columns=None):
    """Independent full-plane reference for the coordinate sweep."""

    work_dtype = (
        torch.float64
        if weight.dtype is torch.float64 or hessian.dtype is torch.float64
        else torch.float32
    )
    w = weight.to(dtype=work_dtype)
    sigma = hessian.to(dtype=work_dtype)
    b = w.clone()
    diagonal = sigma.diagonal()
    if dead_columns is None:
        dead = (diagonal <= 0) | ~torch.isfinite(diagonal)
    else:
        dead = dead_columns.to(device=weight.device, dtype=torch.bool)
    dead_by_column = dead.tolist()
    rows, columns = w.shape
    params = [None] * columns
    for grid in sorted(grids, key=lambda grid: grid.start):
        scale = _broadcast_rows(grid.scale, rows, work_dtype)
        zero = _broadcast_rows(
            grid.zero if grid.zero is not None else torch.zeros(rows, dtype=work_dtype),
            rows,
            work_dtype,
        )
        scale, zero = _replace_zero_scale(scale, zero)
        lo = _broadcast_rows(
            grid.code_lo if grid.code_lo is not None else torch.zeros(rows, dtype=work_dtype),
            rows,
            work_dtype,
        )
        hi = _broadcast_rows(
            grid.code_hi
            if grid.code_hi is not None
            else torch.full((rows,), float(grid.maxq), dtype=work_dtype),
            rows,
            work_dtype,
        )
        for column in range(grid.start, grid.end):
            params[column] = (scale, zero, lo, hi)
    residual = torch.zeros_like(b)
    for round_index in range(rounds):
        skip = quantease.quantease_skips_projection(
            round_index, rounds, bool(relax_projection)
        )
        for column in range(columns):
            scale, zero, lo, hi = params[column]
            if dead_by_column[column]:
                new_column = quantease._project_column(
                    w[:, column], scale, zero, lo, hi
                )
            else:
                target = b[:, column] - residual[:, column] / diagonal[column]
                new_column = (
                    target
                    if skip
                    else quantease._project_column(target, scale, zero, lo, hi)
                )
            delta = new_column - b[:, column]
            b[:, column] = new_column
            residual.addr_(delta, sigma[column])
    return b


@pytest.mark.parametrize("relax_projection", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_quantease_chunked_solve_is_bitwise_equal_to_full_plane(
    device, relax_projection, monkeypatch
):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires an accelerator")
    torch.manual_seed(5)
    rows, columns = 6, 9
    x = torch.randn(14, columns, device=device)
    x[:, 0] = 0.0  # exercise the calibration-dead branch
    hessian = x.t() @ x
    weight = torch.randn(rows, columns, device=device)
    grids = [
        QuantEaseGrid(
            0,
            4,
            torch.full((rows, 1), 0.2, device=device),
            torch.full((rows, 1), 4.0, device=device),
            7,
            torch.zeros((rows, 1), device=device),
            torch.full((rows, 1), 7.0, device=device),
        ),
        QuantEaseGrid(
            4,
            9,
            torch.full((rows, 1), 0.1, device=device),
            torch.full((rows, 1), 3.0, device=device),
            7,
            torch.zeros((rows, 1), device=device),
            torch.full((rows, 1), 7.0, device=device),
        ),
    ]
    monkeypatch.setattr(quantease, "_SOLVER_CHUNK_ELEMENTS", 12, raising=False)
    actual = quantease_solve(
        weight,
        hessian,
        grids,
        rounds=3,
        relax_projection=relax_projection,
    )
    expected = _full_plane_solve(
        weight,
        hessian,
        grids,
        rounds=3,
        relax_projection=relax_projection,
    )
    assert torch.equal(actual, expected)


def test_quantease_chunked_objective_matches_full_expression(monkeypatch):
    torch.manual_seed(11)
    rows, columns = 17, 8
    weight = torch.randn(rows, columns, dtype=torch.float64)
    quantized = torch.randn(rows, columns, dtype=torch.float64)
    x = torch.randn(23, columns, dtype=torch.float64)
    hessian = x.t() @ x
    monkeypatch.setattr(quantease, "_OBJECTIVE_CHUNK_ELEMENTS", 25, raising=False)
    actual = quantease_objective(weight, quantized, hessian)
    delta = weight - quantized
    expected = 0.5 * (delta * (delta @ hessian)).sum()
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def _quantize_with_desc_act(weight, x):
    layer = nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=weight.dtype)
    layer.weight.data.copy_(weight)
    layer.eval()
    qcfg = QuantEaseConfig(
        bits=4,
        group_size=4,
        sym=False,
        desc_act=True,
        rounds=2,
        relax_projection=False,
        offload=OffloadConfig(enabled=False),
        mse=0.0,
    )
    solver = QuantEase(layer, qcfg=qcfg)
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(x, None)
    return solver.quantize()


def test_quantease_desc_act_permutation_is_chunk_invariant(monkeypatch):
    torch.manual_seed(19)
    weight = torch.randn(6, 16) * 0.5
    x = torch.randn(24, 16)
    x[:, 0] *= 6.0
    x[:, 5] *= 4.0
    expected = _quantize_with_desc_act(weight, x)
    monkeypatch.setattr(quantease, "_PERMUTE_CHUNK_ELEMENTS", 16, raising=False)
    actual = _quantize_with_desc_act(weight, x)
    for actual_tensor, expected_tensor in zip(actual[:4], expected[:4]):
        assert torch.equal(actual_tensor, expected_tensor)


def test_quantease_objective_peak_memory_bounded_cpu():
    script = f"""
import gc, sys, threading, time, torch
sys.path.insert(0, {str(REPO_ROOT)!r})
from gptqmodel.quantization.quantease import quantease_objective
def rss():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
torch.set_num_threads(4)
torch.manual_seed(0)
sw = torch.randn(64, 64); sq = torch.randn(64, 64); sh = torch.randn(64, 64)
quantease_objective(sw, sq, sh)
del sw, sq, sh
gc.collect()
rows, cols = 4096, 2048
weight = torch.randn(rows, cols)
quantized = torch.randn(rows, cols)
x = torch.randn(cols * 2, cols)
hessian = (x.t() @ x) / x.shape[0]
gc.collect()
base = rss()
peak = [base]
stop = [False]
def sampler():
    while not stop[0]:
        value = rss()
        if value > peak[0]:
            peak[0] = value
        time.sleep(0.001)
thread = threading.Thread(target=sampler)
thread.start()
loss = quantease_objective(weight, quantized, hessian)
stop[0] = True
thread.join()
assert torch.isfinite(loss)
print(peak[0] - base)
"""
    peak_kb = _run_peak_script(script)
    # Full-plane base peaks near 90 MiB; chunked stays under 48 MiB.
    assert peak_kb < 48 * 1024


def test_quantease_solve_peak_memory_bounded_cpu():
    script = f"""
import gc, sys, threading, time, torch
sys.path.insert(0, {str(REPO_ROOT)!r})
from gptqmodel.quantization.quantease import QuantEaseGrid, quantease_solve
def rss():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
torch.set_num_threads(4)
torch.manual_seed(0)
tw = torch.randn(8, 8); tx = torch.randn(16, 8); th = tx.t() @ tx
tg = [QuantEaseGrid(0, 8, torch.full((8, 1), 0.02), torch.full((8, 1), 8.0), 15,
                    torch.zeros((8, 1)), torch.full((8, 1), 15.0))]
quantease_solve(tw, th, tg, rounds=1, relax_projection=False)
del tw, tx, th, tg
gc.collect()
rows, cols, group_size = 16384, 1024, 128
weight = torch.randn(rows, cols)
x = torch.randn(cols * 2, cols)
hessian = (x.t() @ x) / x.shape[0]
grids = [QuantEaseGrid(s, min(s + group_size, cols),
                       torch.full((rows, 1), 0.02), torch.full((rows, 1), 8.0), 15,
                       torch.zeros((rows, 1)), torch.full((rows, 1), 15.0))
         for s in range(0, cols, group_size)]
gc.collect()
base = rss()
peak = [base]
stop = [False]
def sampler():
    while not stop[0]:
        value = rss()
        if value > peak[0]:
            peak[0] = value
        time.sleep(0.001)
thread = threading.Thread(target=sampler)
thread.start()
out = quantease_solve(weight, hessian, grids, rounds=1, relax_projection=False)
stop[0] = True
thread.join()
assert torch.isfinite(out).all()
print(peak[0] - base)
"""
    peak_kb = _run_peak_script(script)
    # Full-plane base peaks near 128 MiB; chunked stays under 112 MiB.
    assert peak_kb < 112 * 1024


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_quantease_solve_peak_memory_bounded_cuda():
    torch.manual_seed(0)
    rows = cols = 4096
    weight = torch.randn(rows, cols, device="cuda")
    x = torch.randn(cols * 2, cols, device="cuda")
    hessian = (x.t() @ x) / x.shape[0]
    del x
    group_size = 128
    grids = [
        QuantEaseGrid(
            s,
            min(s + group_size, cols),
            torch.full((rows, 1), 0.02, device="cuda"),
            torch.full((rows, 1), 8.0, device="cuda"),
            15,
            torch.zeros((rows, 1), device="cuda"),
            torch.full((rows, 1), 15.0, device="cuda"),
        )
        for s in range(0, cols, group_size)
    ]
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = quantease_solve(weight, hessian, grids, rounds=1, relax_projection=False)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    assert torch.isfinite(out).all()
    assert peak < 115 * 1024 * 1024


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_quantease_objective_peak_memory_bounded_cuda():
    torch.manual_seed(0)
    rows, cols = 4096, 4096
    weight = torch.randn(rows, cols, device="cuda")
    quantized = torch.randn(rows, cols, device="cuda")
    x = torch.randn(cols * 2, cols, device="cuda")
    hessian = (x.t() @ x) / x.shape[0]
    del x

    def run():
        return quantease_objective(weight, quantized, hessian)

    def validate(loss):
        assert torch.isfinite(loss)

    report = measure_peak_memory(
        run,
        validate=validate,
        baseline_matmul_shapes=[((456, 4096), (4096, 4096), torch.float32)],
        device="cuda",
    )
    # The chunked objective keeps one delta plane and one Hessian product;
    # the backend matmul workspace is measured separately.
    report.assert_within(24 * MIB, label="QuantEase objective")
