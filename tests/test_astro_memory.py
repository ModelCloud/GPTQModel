# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Astro bounded-scratch regressions and numerical parity guards."""

from __future__ import annotations

import os
import subprocess
import sys
import weakref
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization import astro
from gptqmodel.quantization.astro import astro_preprocess


REPO_ROOT = Path(__file__).resolve().parents[1]


class _LiveBytesProbe(TorchDispatchMode):
    """Track peak live tensor storage allocated during one CPU call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [p for p, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, self.live_bytes())

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


@pytest.fixture
def four_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_astro_large_hessian_spectral_scratch_bounded_cuda():
    rows, columns = 4096, 2048
    torch.manual_seed(23)
    device = torch.device("cuda", torch.cuda.current_device())
    weight = torch.randn((rows, columns), dtype=torch.float16, device=device)
    factor = torch.randn((columns, columns), dtype=torch.float32, device=device)
    hessian = factor.T @ factor + torch.eye(columns, device=device)
    del factor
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
    assert peak < 96 * 1024 * 1024, f"CUDA peak was {peak / 1048576:.1f} MiB"


@pytest.mark.parametrize(
    "hessian_dtype",
    [torch.float16, torch.bfloat16, torch.float32, torch.float64],
    ids=["fp16", "bf16", "fp32", "fp64"],
)
@pytest.mark.parametrize("work_dtype", [torch.float32, torch.float64], ids=["fp32", "fp64"])
@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_normalized_work_hessian_matches_full_plane(
    hessian_dtype, work_dtype, device
):
    columns = 37
    generator = torch.Generator().manual_seed(61)
    source = torch.randn(
        (columns, columns), generator=generator, dtype=torch.float32
    ).to(device=device, dtype=hessian_dtype)
    source_before = source.clone()
    lambda_max = 3.75

    actual = astro._normalized_work_hessian(
        source, lambda_max, work_dtype, torch.device(device)
    )
    expected = (source.to(dtype=torch.float64) / lambda_max).to(dtype=work_dtype)

    assert actual.shape == (columns, columns)
    assert actual.dtype is work_dtype
    assert torch.equal(actual, expected)
    assert torch.equal(source, source_before)


def test_normalized_work_hessian_accepts_strided_hessian():
    columns = 29
    storage = torch.randn((columns * 2, columns * 2), dtype=torch.float64)
    hessian = storage[::2, ::2]
    assert not hessian.is_contiguous()
    before = hessian.clone()

    actual = astro._normalized_work_hessian(
        hessian, 2.5, torch.float32, torch.device("cpu")
    )
    expected = (hessian / 2.5).to(dtype=torch.float32)

    assert torch.equal(actual, expected)
    assert torch.equal(hessian, before)


def test_astro_normalized_staging_peak_bounded_cpu(monkeypatch):
    rows, columns = 4, 4096
    generator = torch.Generator().manual_seed(67)
    weight = torch.randn((rows, columns), generator=generator, dtype=torch.float32)
    hessian = torch.eye(columns, dtype=torch.float32)
    # Keep the test focused on the normalized-Hessian staging after the
    # spectral step instead of paying for a full Lanczos recurrence.
    monkeypatch.setattr(astro, "_lanczos_lambda_max", lambda _hessian, _tol: 1.0)

    probe = _LiveBytesProbe(ignore=(weight, hessian))
    with probe:
        result = astro_preprocess(
            weight,
            hessian,
            beta=1e-3,
            iterations=1,
            group_size=128,
            work_dtype=torch.float32,
            device="cpu",
        )
    assert torch.isfinite(result).all()
    # The full FP64 copy alone is 128 MiB; keeping it beside the 64 MiB FP32
    # working plane peaks at 192 MiB, while the chunked build stays near 128 MiB.
    assert probe.peak < 160 * 1024 * 1024, (
        f"normalized Hessian staging peak was {probe.peak / 1048576:.1f} MiB"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_astro_normalized_staging_peak_bounded_cuda():
    rows, columns = 512, 4096
    torch.manual_seed(71)
    device = torch.device("cuda", torch.cuda.current_device())
    weight = torch.randn((rows, columns), dtype=torch.float16, device=device)
    factor = torch.randn((columns, columns), dtype=torch.float32, device=device)
    hessian = factor.T @ factor + torch.eye(columns, device=device)
    del factor
    weight_before = weight.clone()
    hessian_before = hessian.clone()
    warm = astro_preprocess(
        weight, hessian, beta=1e-3, iterations=1, group_size=128, device=device
    )
    del warm
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)

    result = astro_preprocess(
        weight, hessian, beta=1e-3, iterations=1, group_size=128, device=device
    )
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - before
    assert torch.isfinite(result).all()
    assert torch.equal(weight, weight_before)
    assert torch.equal(hessian, hessian_before)
    # Before the staging change the FP64 Hessian and FP32 working copy
    # coexisted, so this shape peaked at 192 MiB. The chunked build peaks
    # near 142 MiB.
    assert peak < 160 * 1024 * 1024, (
        f"normalized Hessian staging peak was {peak / 1048576:.1f} MiB"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_astro_projection_scratch_bounded_cuda():
    rows, columns, group_size = 4096, 1024, 128
    device = torch.device("cuda", torch.cuda.current_device())
    values = torch.randn((rows, columns), dtype=torch.float32, device=device)
    radii = torch.linspace(
        0.1, 0.5, columns // group_size, dtype=torch.float64, device=device
    )
    astro._apply_grouped_prox_(values, group_size, radii)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    before = torch.cuda.memory_allocated(device)

    astro._apply_grouped_prox_(values, group_size, radii)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) - before
    assert peak < 10 * 1024 * 1024, f"projection peak was {peak / 1048576:.1f} MiB"


def test_astro_projection_live_bytes_bounded_cpu():
    rows, columns, group_size = 4096, 1024, 128
    values = torch.randn((rows, columns), dtype=torch.float32)
    radii = torch.linspace(
        0.1, 0.5, columns // group_size, dtype=torch.float64
    )
    probe = _LiveBytesProbe(ignore=(values,))
    with probe:
        astro._apply_grouped_prox_(values, group_size, radii)
    assert probe.peak < 10 * 1024 * 1024, (
        f"projection live bytes were {probe.peak / 1048576:.1f} MiB"
    )


def test_astro_projection_chunking_is_bitwise_equal():
    generator = torch.Generator().manual_seed(31)
    values = torch.randn((257, 37), generator=generator, dtype=torch.float32)
    radii = torch.tensor([0.1, 0.4, 0.7, 0.2, 0.9, 0.3], dtype=torch.float64)
    small = values.clone()
    large = values.clone()
    astro._apply_grouped_prox_(small, 7, radii)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(astro, "_PROX_BATCH_BYTES", 1 << 30)
        astro._apply_grouped_prox_(large, 7, radii)
    assert torch.equal(small, large)


@pytest.mark.parametrize(
    "work_dtype", [torch.float32, torch.float64], ids=["fp32", "fp64"]
)
@pytest.mark.parametrize(
    "group_size", [64, -1], ids=["grouped", "per-channel"]
)
def test_astro_lanczos_path_matches_fp64_oracle(
    four_threads, work_dtype, group_size
):
    rows, columns, iterations = 3, 512, 2
    generator = torch.Generator().manual_seed(211)
    weight = torch.randn((rows, columns), generator=generator, dtype=torch.float64) * 0.5
    samples = torch.randn((64, columns), generator=generator, dtype=torch.float32)
    hessian = (samples.T @ samples) * (2.0 / samples.shape[0]) + torch.eye(columns) * 1e-3
    source_weight = weight.to(work_dtype)
    source_hessian = hessian if work_dtype is torch.float32 else hessian.double()
    weight_before = source_weight.clone()
    hessian_before = source_hessian.clone()
    expected = _oracle_astro(
        source_weight.double().numpy(),
        source_hessian.numpy(),
        beta=0.3,
        iterations=iterations,
        group_size=group_size,
    )
    actual = astro_preprocess(
        source_weight,
        source_hessian,
        beta=0.3,
        iterations=iterations,
        group_size=group_size,
        work_dtype=work_dtype,
        device="cpu",
    )
    tolerance = 1e-5 if work_dtype is torch.float32 else 1e-10
    torch.testing.assert_close(
        actual.double(), torch.from_numpy(expected), atol=tolerance, rtol=tolerance
    )
    assert actual.dtype == source_weight.dtype
    assert torch.equal(source_weight, weight_before)
    assert torch.equal(source_hessian, hessian_before)


def test_astro_lanczos_orthogonal_spike_uses_safe_step(four_threads):
    start = torch.randn(512, generator=torch.Generator().manual_seed(astro._LANCZOS_SEED), dtype=torch.float64)
    spike = torch.zeros_like(start)
    spike[:2] = torch.stack((start[1], -start[0]))
    spike /= spike.norm()
    hessian = torch.eye(512, dtype=torch.float64) + 8 * spike.outer(spike)
    weight = torch.zeros(1, 512, dtype=torch.float64)
    weight[0, 0] = 1
    # The leading eigenvalue is 9 even though the starting vector has eigenvalue 1.
    actual = astro_preprocess(weight, hessian, beta=0.45, iterations=1, work_dtype=torch.float64)
    torch.testing.assert_close(actual, weight * 0.95, rtol=1e-12, atol=1e-12)


def test_astro_lanczos_spectral_radius_controls(four_threads):
    columns = 512
    torch.manual_seed(37)
    samples = torch.randn((96, columns))
    hessian = (samples.T @ samples) * (2.0 / samples.shape[0]) + torch.eye(columns) * 1e-3
    hessian64 = hessian.double()
    expected = torch.linalg.eigvalsh(hessian64)[-1].item()
    actual = astro._lanczos_lambda_max(hessian64, 1e-12)
    assert actual is not None
    assert abs(actual - expected) <= 1e-12 * abs(expected)

    identity = torch.eye(columns, dtype=torch.float64)
    assert astro._lanczos_lambda_max(identity, 1e-12) == pytest.approx(
        1.0, rel=1e-12, abs=0.0
    )

    factor = torch.randn((12, columns))
    rank_deficient = factor.T @ factor
    expected_rank = torch.linalg.eigvalsh(rank_deficient.double())[-1].item()
    actual_rank = astro._lanczos_lambda_max(rank_deficient.double(), 1e-12)
    assert actual_rank is not None
    assert abs(actual_rank - expected_rank) <= 1e-12 * abs(expected_rank)

    diagonal = torch.linspace(1.0, 10.0, columns, dtype=torch.float64)
    diagonal[-2] = 10.0 - 1e-9
    clustered = torch.diag(diagonal)
    assert astro._lanczos_lambda_max(clustered, 1e-12) is None

    negative = -torch.eye(columns, dtype=torch.float64)
    assert astro._lanczos_lambda_max(negative, 1e-12) is None


def test_astro_lanczos_fallback_for_clustered_spectrum(four_threads):
    columns = 512
    generator = torch.Generator().manual_seed(41)
    diagonal = torch.linspace(1.0, 10.0, columns, dtype=torch.float64)
    diagonal[-2] = 10.0 - 1e-9
    hessian = torch.diag(diagonal)
    weight = torch.randn((2, columns), generator=generator, dtype=torch.float64) * 0.5
    expected = _oracle_astro(
        weight.numpy(), hessian.numpy(), beta=0.5, iterations=1, group_size=64
    )
    actual = astro_preprocess(
        weight,
        hessian,
        beta=0.5,
        iterations=1,
        group_size=64,
        work_dtype=torch.float64,
    )
    assert np.max(np.abs(actual.numpy() - expected)) <= 1e-10


@pytest.mark.parametrize(
    "work_dtype", [torch.float32, torch.float64], ids=["fp32", "fp64"]
)
def test_astro_lanczos_large_extreme_scale_hessian(four_threads, work_dtype):
    columns, rows = 512, 3
    generator = torch.Generator().manual_seed(43)
    weight = torch.randn((rows, columns), generator=generator, dtype=torch.float64) * 0.5
    diagonal = torch.ones(columns, dtype=work_dtype)
    diagonal[0] = 2.0**127
    hessian = torch.diag(diagonal)
    expected = _oracle_astro(
        weight.numpy(),
        hessian.double().numpy(),
        beta=0.3,
        iterations=2,
        group_size=64,
    )
    actual = astro_preprocess(
        weight.to(work_dtype),
        hessian,
        beta=0.3,
        iterations=2,
        group_size=64,
        work_dtype=work_dtype,
    )
    tolerance = 1e-5 if work_dtype is torch.float32 else 1e-10
    assert np.max(np.abs(actual.double().numpy() - expected)) <= tolerance


def test_astro_lanczos_repeats_are_bitwise_deterministic(four_threads):
    columns = 512
    generator = torch.Generator().manual_seed(47)
    samples = torch.randn((64, columns), generator=generator, dtype=torch.float32)
    hessian = (samples.T @ samples) * (2.0 / 64) + torch.eye(columns) * 1e-3
    weight = torch.randn((4, columns), generator=generator, dtype=torch.float64)
    kwargs = {
        "beta": 0.4,
        "iterations": 3,
        "group_size": 64,
        "work_dtype": torch.float64,
        "device": "cpu",
    }
    first = astro_preprocess(weight, hessian, **kwargs)
    second = astro_preprocess(weight, hessian, **kwargs)
    assert torch.equal(first, second)


def test_astro_lanczos_rejects_negative_large_hessian(four_threads):
    columns = 512
    hessian = -torch.eye(columns, dtype=torch.float64)
    with pytest.raises(ValueError, match="positive"):
        astro_preprocess(
            torch.zeros((2, columns), dtype=torch.float64),
            hessian,
            beta=0.1,
            iterations=1,
            group_size=64,
            work_dtype=torch.float64,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires an accelerator")
def test_astro_lanczos_gpu_repeats_are_bitwise_deterministic():
    columns = 512
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator().manual_seed(53)
    samples = torch.randn((64, columns), generator=generator, dtype=torch.float32).cuda()
    hessian = (samples.T @ samples) * (2.0 / 64) + torch.eye(columns, device=device) * 1e-3
    weight = torch.randn((4, columns), generator=generator).cuda()
    kwargs = {"beta": 0.4, "iterations": 3, "group_size": 64, "device": device}
    first = astro_preprocess(weight, hessian, **kwargs)
    second = astro_preprocess(weight, hessian, **kwargs)
    assert torch.equal(first, second)


@pytest.mark.parametrize("work_dtype", [torch.float32, torch.float64])
def test_astro_small_hessian_preserves_step_size(four_threads, work_dtype):
    # The single active coordinate has curvature 16 and threshold 0.5.
    # Scaling the whole objective cannot change its minimizer 1 - 0.5 / 16.
    diagonal = torch.ones(512, dtype=torch.float64)
    diagonal[0] = 16
    weight = torch.zeros(1, 512, dtype=work_dtype)
    weight[0, 0] = 1
    expected = weight * (1 - 0.5 / 16)
    actual = astro_preprocess(
        weight, torch.diag(diagonal * 1e-20), beta=0.5e-20, iterations=5, work_dtype=work_dtype,
    )
    torch.testing.assert_close(actual, expected)
