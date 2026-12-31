# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded-scratch and numerical parity regressions for DRQ refinement."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gptqmodel.quantization import drq
from gptqmodel.quantization.drq import refine_drq


_PEAK_LIMIT_BYTES = 160 * 1024 * 1024
_MEMORY_ROWS = 4096
_MEMORY_COLS = 1024
_MEMORY_GROUPS = 16
_MEMORY_BITS = 4


def _memory_inputs(device: torch.device):
    generator = torch.Generator(device="cpu").manual_seed(2026)
    max_code = (1 << _MEMORY_BITS) - 1
    weight = torch.randn(
        _MEMORY_ROWS,
        _MEMORY_COLS,
        generator=generator,
        dtype=torch.float64,
    ).to(device)
    codes = torch.randint(
        0,
        max_code + 1,
        (_MEMORY_ROWS, _MEMORY_COLS),
        generator=generator,
        dtype=torch.int64,
    ).to(device)
    scales = (
        torch.rand(
            _MEMORY_ROWS,
            _MEMORY_GROUPS,
            generator=generator,
            dtype=torch.float64,
        )
        * 0.5
        + 0.25
    ).to(device)
    zeros = torch.randint(
        0,
        max_code + 1,
        (_MEMORY_ROWS, _MEMORY_GROUPS),
        generator=generator,
        dtype=torch.int64,
    ).to(device=device, dtype=torch.float64)
    return weight, codes, scales, zeros


def _run_memory_probe(device: torch.device):
    weight, codes, scales, zeros = _memory_inputs(device)
    kwargs = {
        "weight": weight,
        "codes": codes,
        "scales": scales,
        "zeros": zeros,
        "g_idx": None,
        "bits": _MEMORY_BITS,
        "group_size": _MEMORY_COLS // _MEMORY_GROUPS,
        "rows": None,
        "alpha": 0.0,
        "beta": 0.25,
        "rounds": 0,
        "shortlist": 8,
        "fractions": (0.5, 1.0),
        "tolerance": 0.03,
        "work_dtype": torch.float64,
    }
    return kwargs


def _refinement_probe_kwargs(device: torch.device):
    rows, cols, groups, bits = 2048, 2048, 32, 4
    generator = torch.Generator(device="cpu").manual_seed(2027)
    max_code = (1 << bits) - 1
    weight = torch.randn(rows, cols, generator=generator, dtype=torch.float64).to(device)
    codes = torch.randint(0, max_code + 1, (rows, cols), generator=generator, dtype=torch.int64).to(device)
    scales = (torch.rand(rows, groups, generator=generator, dtype=torch.float64) * 0.5 + 0.25).to(device)
    zeros = torch.randint(0, max_code + 1, (rows, groups), generator=generator, dtype=torch.int64).to(
        device=device, dtype=torch.float64
    )
    calibration = torch.randn(128, cols, generator=generator, dtype=torch.float64).to(device)
    return {
        "weight": weight,
        "codes": codes,
        "scales": scales,
        "zeros": zeros,
        "g_idx": None,
        "bits": bits,
        "group_size": cols // groups,
        "rows": calibration,
        "alpha": 0.3,
        "beta": 0.25,
        "rounds": 1,
        "shortlist": 8,
        "fractions": (0.5, 1.0),
        "tolerance": 0.03,
        "work_dtype": torch.float64,
    }


def _profiled_peak_bytes(fn) -> tuple[int, object]:
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU],
        profile_memory=True,
    ) as profiler:
        result = fn()
    events = [event for event in profiler.events() if getattr(event, "self_cpu_memory_usage", 0)]
    events.sort(key=lambda event: event.time_range.start)
    live = 0
    peak = 0
    for event in events:
        live += event.self_cpu_memory_usage
        peak = max(peak, live)
    return peak, result


def test_drq_peak_scratch_bounded_cpu():
    kwargs = _run_memory_probe(torch.device("cpu"))
    peak, result = _profiled_peak_bytes(lambda: refine_drq(**kwargs))
    assert result.codes.shape == (kwargs["codes"].shape)
    assert result.weight.shape == (kwargs["weight"].shape)
    assert peak <= _PEAK_LIMIT_BYTES, (
        f"DRQ CPU peak {peak / 1048576:.1f} MiB exceeds {_PEAK_LIMIT_BYTES / 1048576:.1f} MiB"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_drq_peak_scratch_bounded_cuda():
    device = torch.device("cuda")
    kwargs = _run_memory_probe(device)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = refine_drq(**kwargs)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    assert result.codes.shape == (kwargs["codes"].shape)
    assert result.weight.shape == (kwargs["weight"].shape)
    assert peak <= _PEAK_LIMIT_BYTES, (
        f"DRQ CUDA peak {peak / 1048576:.1f} MiB exceeds {_PEAK_LIMIT_BYTES / 1048576:.1f} MiB"
    )


def test_drq_refinement_peak_scratch_bounded_cpu():
    kwargs = _refinement_probe_kwargs(torch.device("cpu"))
    peak, result = _profiled_peak_bytes(lambda: refine_drq(**kwargs))
    assert result.codes.shape == kwargs["codes"].shape
    limit = 192 * 1024 * 1024
    assert peak <= limit, f"DRQ refinement CPU peak {peak / 1048576:.1f} MiB exceeds {limit / 1048576:.1f} MiB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_drq_refinement_peak_scratch_bounded_cuda():
    device = torch.device("cuda")
    kwargs = _refinement_probe_kwargs(device)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = refine_drq(**kwargs)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    assert result.codes.shape == kwargs["codes"].shape
    limit = 224 * 1024 * 1024
    assert peak <= limit, f"DRQ refinement CUDA peak {peak / 1048576:.1f} MiB exceeds {limit / 1048576:.1f} MiB"


def test_drq_chunked_decode_matches_oracle_across_row_chunks():
    rows, cols, group_size, bits = 2100, 512, 16, 3
    groups = cols // group_size
    max_code = (1 << bits) - 1
    generator = torch.Generator(device="cpu").manual_seed(4096)
    weight = torch.randn(rows, cols, generator=generator, dtype=torch.float64)
    codes = torch.randint(0, max_code + 1, (rows, cols), generator=generator, dtype=torch.int64)
    scales = torch.rand(rows, groups, generator=generator, dtype=torch.float64) * 0.5 + 0.25
    zeros = torch.randint(
        0,
        max_code + 1,
        (rows, groups),
        generator=generator,
        dtype=torch.int64,
    ).to(torch.float64)
    offsets = torch.randn(rows, groups, generator=generator, dtype=torch.float64) * 0.05
    code_lo = torch.zeros((rows, groups), dtype=torch.int64)
    code_hi = torch.full((rows, groups), max_code, dtype=torch.int64)

    result = refine_drq(
        weight=weight,
        codes=codes,
        scales=scales,
        zeros=zeros,
        g_idx=None,
        bits=bits,
        group_size=group_size,
        rows=None,
        alpha=0.0,
        beta=0.25,
        rounds=0,
        shortlist=4,
        fractions=(0.5, 1.0),
        tolerance=0.03,
        work_dtype=torch.float64,
        code_lo=code_lo,
        code_hi=code_hi,
        offsets=offsets,
    )

    group_map = np.arange(cols, dtype=np.int64) // group_size
    expected = scales.numpy()[:, group_map] * codes.numpy() + offsets.numpy()[:, group_map]
    np.testing.assert_allclose(result.weight.numpy(), expected, rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(result.codes.numpy(), codes.numpy())
    assert result.codes.dtype == codes.dtype
    expected_loss = float(np.sum((expected - weight.numpy()) ** 2))
    assert float(result.diagnostics["final_search_loss"]) == pytest.approx(expected_loss, rel=1e-10, abs=1e-10)
    assert int(result.diagnostics["changed_codes"]) == 0


def test_drq_offsets_and_code_bounds_match_oracle():
    rows, cols, group_size, bits = 32, 24, 6, 2
    groups = cols // group_size
    generator = torch.Generator(device="cpu").manual_seed(99)
    weight = torch.randn(rows, cols, generator=generator, dtype=torch.float64)
    codes = torch.randint(0, 3, (rows, cols), generator=generator, dtype=torch.int64)
    scales = torch.rand(rows, groups, generator=generator, dtype=torch.float64) * 0.5 + 0.25
    zeros = torch.zeros((rows, groups), dtype=torch.float64)
    offsets = torch.randn(rows, groups, generator=generator, dtype=torch.float64) * 0.05
    code_lo = torch.zeros((rows, groups), dtype=torch.int64)
    code_hi = torch.full((rows, groups), 2, dtype=torch.int64)

    result = refine_drq(
        weight=weight,
        codes=codes,
        scales=scales,
        zeros=zeros,
        g_idx=None,
        bits=bits,
        group_size=group_size,
        rows=None,
        alpha=0.3,
        beta=0.5,
        rounds=2,
        shortlist=4,
        fractions=(0.5, 1.0),
        tolerance=0.03,
        work_dtype=torch.float64,
        code_lo=code_lo,
        code_hi=code_hi,
        offsets=offsets,
    )

    group_map = np.arange(cols, dtype=np.int64) // group_size
    scale_cols = scales.numpy()[:, group_map]
    offset_cols = offsets.numpy()[:, group_map]
    expected = scale_cols * result.codes.numpy() + offset_cols
    np.testing.assert_allclose(result.weight.numpy(), expected, rtol=0.0, atol=1e-12)
    errors = expected - weight.numpy()
    loss = float(np.sum(errors * errors))
    penalty = float(np.linalg.svd(errors, compute_uv=False)[0] ** 2)
    objective = loss + 0.3 * penalty
    assert float(result.diagnostics["final_search_loss"]) == pytest.approx(loss, rel=1e-10, abs=1e-10)
    assert float(result.diagnostics["final_j"]) == pytest.approx(objective, rel=1e-10, abs=1e-10)
    assert bool((result.codes >= 0).all()) and bool((result.codes <= 2).all())


def test_safe_cholesky_inplace_retries_with_jitter():
    base = torch.tensor([[1.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    factor = torch.empty_like(base)

    def fill(matrix, jitter):
        matrix.copy_(base)
        if jitter != 0.0:
            matrix.diagonal().add_(jitter)

    fill(factor, 0.0)
    jitter = drq._safe_cholesky_inplace(factor, fill)
    assert jitter > 0.0
    expected = base + jitter * torch.eye(2, dtype=torch.float64)
    torch.testing.assert_close(factor @ factor.T, expected, atol=1e-12, rtol=1e-12)
