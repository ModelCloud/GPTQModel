# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Astro bounded-scratch regressions and numerical parity guards."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from gptqmodel.quantization import astro
from gptqmodel.quantization.astro import astro_preprocess


REPO_ROOT = Path(__file__).resolve().parents[1]


def _oracle_prox(v: np.ndarray, radius: float) -> np.ndarray:
    """Proximal operator of ``radius * ||.||_inf`` by bisection."""

    v = np.asarray(v, dtype=np.float64)
    if radius <= 0.0:
        return v.copy()
    if np.abs(v).sum() <= radius:
        return np.zeros_like(v)
    lo, hi = 0.0, float(np.abs(v).max())
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        residual = np.maximum(np.abs(v) - mid, 0.0).sum() - radius
        if residual > 0.0:
            lo = mid
        else:
            hi = mid
    theta = 0.5 * (lo + hi)
    return np.sign(v) * np.minimum(np.abs(v), theta)


def _oracle_astro(
    weight: np.ndarray,
    hessian: np.ndarray,
    *,
    beta: float,
    iterations: int,
    group_size: int,
    hessian_scale: float = 1.0,
) -> np.ndarray:
    """Independent FP64 reference of the paper's Astro objective and solver."""

    w0 = np.asarray(weight, dtype=np.float64)
    h = np.asarray(hessian, dtype=np.float64) * hessian_scale
    if iterations <= 0 or beta <= 0.0 or w0.size == 0:
        return w0.copy()
    eigmax = float(np.linalg.eigvalsh(h)[-1])
    if eigmax <= 0.0:
        if np.count_nonzero(h) == 0:
            return w0.copy()
        raise ValueError("oracle requires a positive Hessian eigenvalue")
    eta = 1.0 / eigmax
    columns = w0.shape[1]
    width = columns if group_size <= 0 else min(int(group_size), columns)
    diagonal = np.diag(h)
    amplitudes = []
    for start in range(0, diagonal.size, width):
        energy = float(diagonal[start : start + width].sum())
        amplitudes.append(np.sqrt(max(energy, 0.0)))
    amplitudes = np.asarray(amplitudes, dtype=np.float64)
    if amplitudes.sum() == 0.0:
        return w0.copy()
    alpha = amplitudes / amplitudes.mean()
    radii = eta * beta * alpha
    starts = list(range(0, columns, width))
    u = w0.copy()
    for _ in range(iterations):
        v = u - eta * ((u - w0) @ h)
        nxt = np.empty_like(v)
        for row in range(v.shape[0]):
            for index, start in enumerate(starts):
                end = min(start + width, columns)
                nxt[row, start:end] = _oracle_prox(v[row, start:end], float(radii[index]))
        u = nxt
    return u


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


@pytest.mark.parametrize("group_size", [4, -1, 8], ids=["grouped", "per-channel", "wide-group"])
@pytest.mark.parametrize("work_dtype", [torch.float32, torch.float64], ids=["fp32", "fp64"])
def test_chunked_astro_matches_fp64_oracle(monkeypatch, group_size, work_dtype):
    rows, columns, iterations = 96, 16, 3
    generator = torch.Generator().manual_seed(101)
    weight = torch.randn((rows, columns), generator=generator, dtype=work_dtype) * 0.5
    factor = torch.randn((columns, columns), generator=generator, dtype=torch.float32)
    hessian = factor.T @ factor + torch.eye(columns)
    expected = _oracle_astro(
        weight.numpy(),
        hessian.numpy(),
        beta=0.3,
        iterations=iterations,
        group_size=group_size,
    )
    expected_tensor = torch.from_numpy(expected).to(work_dtype)

    monkeypatch.setattr(
        astro,
        "_WORK_CHUNK_BYTES",
        16 * columns * torch.empty(0, dtype=work_dtype).element_size(),
    )
    if group_size == 8:
        monkeypatch.setattr(astro, "_PROX_BATCH_BYTES", 512)

    actual = astro_preprocess(
        weight,
        hessian,
        beta=0.3,
        iterations=iterations,
        group_size=group_size,
        work_dtype=work_dtype,
    )
    tolerance = 1e-5 if work_dtype is torch.float32 else 1e-10
    torch.testing.assert_close(actual, expected_tensor, atol=tolerance, rtol=tolerance)

    monkeypatch.setattr(astro, "_WORK_CHUNK_BYTES", 1 << 30)
    monkeypatch.setattr(astro, "_PROX_BATCH_BYTES", 8 * 1024 * 1024)
    reference = astro_preprocess(
        weight,
        hessian,
        beta=0.3,
        iterations=iterations,
        group_size=group_size,
        work_dtype=work_dtype,
    )
    chunk_tolerance = 1e-6 if work_dtype is torch.float32 else 1e-12
    torch.testing.assert_close(actual, reference, atol=chunk_tolerance, rtol=chunk_tolerance)


def test_chunked_astro_preserves_strided_weight_and_nonfinite_guards(monkeypatch):
    rows, columns = 48, 12
    generator = torch.Generator().manual_seed(13)
    storage = torch.randn((columns, rows), generator=generator, dtype=torch.float32)
    weight = storage.T
    assert not weight.is_contiguous()
    factor = torch.randn((columns, columns), generator=generator, dtype=torch.float32)
    hessian = factor.T @ factor + torch.eye(columns)
    monkeypatch.setattr(astro, "_WORK_CHUNK_BYTES", 8 * columns * 4)

    actual = astro_preprocess(
        weight, hessian, beta=0.2, iterations=2, group_size=4
    )
    expected = astro_preprocess(
        weight.contiguous(), hessian, beta=0.2, iterations=2, group_size=4
    )
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    bad = weight.contiguous()
    bad[-1, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        astro_preprocess(bad, hessian, beta=0.2, iterations=2, group_size=4)

    wide = torch.zeros((rows, columns), dtype=torch.float64)
    wide[-1, 0] = 1e300
    with pytest.raises(ValueError, match="non-finite"):
        astro_preprocess(
            wide,
            hessian.double(),
            beta=0.2,
            iterations=2,
            group_size=4,
            work_dtype=torch.float32,
        )


def test_astro_row_chunk_allocations_are_bounded_cpu():
    rows, columns = 16384, 1024
    torch.manual_seed(17)
    weight = torch.randn((rows, columns), dtype=torch.float16)
    factor = torch.randn((columns, columns), dtype=torch.float32)
    hessian = factor.T @ factor + torch.eye(columns)

    with torch.profiler.profile(profile_memory=True) as profile:
        result = astro_preprocess(
            weight, hessian, beta=1e-3, iterations=1, group_size=128
        )

    assert torch.isfinite(result).all()
    largest = max(
        event.cpu_memory_usage for event in profile.events() if event.cpu_memory_usage > 0
    )
    assert largest < 40 * 1024 * 1024, (
        f"largest CPU allocation was {largest / 1048576:.1f} MiB"
    )


def test_astro_peak_memory_bounded_cpu():
    script = f"""
import gc, sys, threading, time, torch
sys.path.insert(0, {str(REPO_ROOT)!r})
from gptqmodel.quantization.astro import astro_preprocess
def rss():
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
torch.set_num_threads(4)
torch.manual_seed(0)
rows, cols = 16384, 1024
weight = torch.randn(rows, cols, dtype=torch.float16)
x = torch.randn(cols, cols, dtype=torch.float32)
hessian = x.T @ x + torch.eye(cols)
del x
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
result = astro_preprocess(weight, hessian, beta=1e-3, iterations=2, group_size=128)
stop[0] = True
thread.join()
assert torch.isfinite(result).all()
print(peak[0] - base)
"""
    peak_kb = _run_peak_script(script)
    assert peak_kb < 150 * 1024


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_astro_peak_memory_bounded_cuda():
    rows, columns = 16384, 1024
    torch.manual_seed(0)
    device = torch.device("cuda", torch.cuda.current_device())
    weight = torch.randn((rows, columns), dtype=torch.float16, device=device)
    x = torch.randn((columns, columns), dtype=torch.float32, device=device)
    hessian = x.T @ x + torch.eye(columns, device=device)
    del x
    warm = astro_preprocess(
        weight, hessian, beta=1e-3, iterations=1, group_size=128, device=device
    )
    del warm
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)

    result = astro_preprocess(
        weight, hessian, beta=1e-3, iterations=2, group_size=128, device=device
    )
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - before
    assert torch.isfinite(result).all()
    assert peak < 150 * 1024 * 1024, f"CUDA peak was {peak / 1048576:.1f} MiB"
