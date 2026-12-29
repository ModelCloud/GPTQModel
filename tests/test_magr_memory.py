# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""MagR bounded-scratch regressions and numerical parity guards."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from gptqmodel.quantization import magr
from gptqmodel.quantization.magr import magr_preprocess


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
    projection = np.sign(v) * np.maximum(np.abs(v) - theta, 0.0)
    return v - projection


def _oracle_magr(
    weight: np.ndarray,
    hessian: np.ndarray,
    *,
    alpha: float,
    iterations: int,
    group_size: int,
) -> np.ndarray:
    """Independent FP64 reference of the paper's Algorithm 1."""

    w0 = np.asarray(weight, dtype=np.float64)
    h = np.asarray(hessian, dtype=np.float64)
    if iterations <= 0 or alpha <= 0.0:
        return w0.copy()
    eigmax = float(np.linalg.eigvalsh(h)[-1])
    if eigmax <= 0.0:
        return w0.copy()
    eta = 1.0 / eigmax
    radius = eta * alpha
    columns = w0.shape[1]
    width = columns if group_size <= 0 else min(int(group_size), columns)
    starts = list(range(0, columns, width))
    u = w0.copy()
    for _ in range(iterations):
        v = u - eta * ((u - w0) @ h)
        nxt = np.empty_like(v)
        for row in range(v.shape[0]):
            for start in starts:
                end = min(start + width, columns)
                nxt[row, start:end] = _oracle_prox(v[row, start:end], radius)
        u = nxt
    return u


def _run_peak_script(script: str) -> int:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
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
def test_chunked_magr_matches_fp64_oracle(monkeypatch, group_size, work_dtype):
    rows, columns, iterations = 96, 16, 3
    generator = torch.Generator().manual_seed(101)
    weight = torch.randn((rows, columns), generator=generator, dtype=work_dtype) * 0.5
    factor = torch.randn((columns, columns), generator=generator, dtype=torch.float32)
    hessian = factor.T @ factor + torch.eye(columns)
    expected = _oracle_magr(weight.numpy(), hessian.numpy(), alpha=0.3, iterations=iterations, group_size=group_size)
    expected_tensor = torch.from_numpy(expected).to(work_dtype)

    # Force several output-row chunks and, for the wide-group case, a
    # projection block smaller than a single group's rows.
    monkeypatch.setattr(
        magr,
        "_WORK_CHUNK_BYTES",
        16 * columns * torch.empty(0, dtype=work_dtype).element_size(),
        raising=False,
    )
    if group_size == 8:
        monkeypatch.setattr(magr, "_PROX_BATCH_BYTES", 512)

    actual = magr_preprocess(
        weight,
        hessian,
        alpha=0.3,
        iterations=iterations,
        group_size=group_size,
        work_dtype=work_dtype,
    )
    tolerance = 1e-5 if work_dtype is torch.float32 else 1e-10
    torch.testing.assert_close(actual, expected_tensor, atol=tolerance, rtol=tolerance)

    # The row-chunked path must also agree with the unchunked solver on the
    # same device; only the addmm row count changes.
    monkeypatch.setattr(magr, "_WORK_CHUNK_BYTES", 1 << 30, raising=False)
    monkeypatch.setattr(magr, "_PROX_BATCH_BYTES", 8 * 1024 * 1024)
    reference = magr_preprocess(
        weight,
        hessian,
        alpha=0.3,
        iterations=iterations,
        group_size=group_size,
        work_dtype=work_dtype,
    )
    chunk_tolerance = 1e-6 if work_dtype is torch.float32 else 1e-12
    torch.testing.assert_close(actual, reference, atol=chunk_tolerance, rtol=chunk_tolerance)


def test_chunked_magr_preserves_strided_weight_and_nonfinite_guards(monkeypatch):
    rows, columns = 48, 12
    generator = torch.Generator().manual_seed(13)
    storage = torch.randn((columns, rows), generator=generator, dtype=torch.float32)
    weight = storage.T
    assert not weight.is_contiguous()
    factor = torch.randn((columns, columns), generator=generator, dtype=torch.float32)
    hessian = factor.T @ factor + torch.eye(columns)
    monkeypatch.setattr(magr, "_WORK_CHUNK_BYTES", 8 * columns * 4, raising=False)

    actual = magr_preprocess(weight, hessian, alpha=0.2, iterations=2, group_size=4)
    expected = magr_preprocess(weight.contiguous(), hessian, alpha=0.2, iterations=2, group_size=4)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    # A non-finite value in a later row chunk must still be rejected.
    bad = weight.contiguous()
    bad[-1, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite weight"):
        magr_preprocess(bad, hessian, alpha=0.2, iterations=2, group_size=4)

    # A narrowing cast that overflows in a later chunk must also be rejected.
    wide = torch.zeros((rows, columns), dtype=torch.float64)
    wide[-1, 0] = 1e300
    with pytest.raises(ValueError, match="after dtype conversion"):
        magr_preprocess(
            wide,
            hessian.double(),
            alpha=0.2,
            iterations=2,
            group_size=4,
            work_dtype=torch.float32,
        )


def test_magr_row_chunk_allocations_are_bounded_cpu():
    rows, columns = 16384, 1024
    torch.manual_seed(17)
    weight = torch.randn((rows, columns), dtype=torch.float16)
    factor = torch.randn((columns, columns), dtype=torch.float32)
    hessian = factor.T @ factor + torch.eye(columns)

    with torch.profiler.profile(profile_memory=True) as profile:
        result = magr_preprocess(weight, hessian, alpha=1e-3, iterations=1, group_size=128)

    assert torch.isfinite(result).all()
    largest = max(event.cpu_memory_usage for event in profile.events() if event.cpu_memory_usage > 0)
    # Full-plane clones and work buffers are 64 MiB here; bounded chunks keep
    # every single operator allocation below 40 MiB.
    assert largest < 40 * 1024 * 1024, f"largest CPU allocation was {largest / 1048576:.1f} MiB"


def test_magr_peak_memory_bounded_cpu():
    script = f"""
import gc, sys, threading, time, torch
sys.path.insert(0, {str(REPO_ROOT)!r})
from gptqmodel.quantization.magr import magr_preprocess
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
result = magr_preprocess(weight, hessian, alpha=1e-3, iterations=2, group_size=128)
stop[0] = True
thread.join()
assert torch.isfinite(result).all()
print(peak[0] - base)
"""
    peak_kb = _run_peak_script(script)
    # Full-plane base peaks near 236 MiB; bounded chunks stay under 150 MiB.
    assert peak_kb < 150 * 1024


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_magr_peak_memory_bounded_cuda():
    rows, columns = 16384, 1024
    torch.manual_seed(0)
    device = torch.device("cuda", torch.cuda.current_device())
    weight = torch.randn((rows, columns), dtype=torch.float16, device=device)
    x = torch.randn((columns, columns), dtype=torch.float32, device=device)
    hessian = x.T @ x + torch.eye(columns, device=device)
    del x
    # Warm cuBLAS/cuSOLVER handles before measuring tensor storage.
    warm = magr_preprocess(weight, hessian, alpha=1e-3, iterations=1, group_size=128, device=device)
    del warm
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)

    result = magr_preprocess(weight, hessian, alpha=1e-3, iterations=2, group_size=128, device=device)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - before
    assert torch.isfinite(result).all()
    # Full-plane base peaks near 228 MiB; bounded chunks stay under 150 MiB.
    assert peak < 150 * 1024 * 1024, f"CUDA peak was {peak / 1048576:.1f} MiB"
