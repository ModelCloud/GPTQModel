#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure TWLA column-feedback transient VRAM and latency.

Run from the repository root:

    CUDA_VISIBLE_DEVICES=4 python -m scripts.bench_twla_feedback_scratch \
        --device cuda:0

The baseline arm is the unchunked Torch rank-one loop that the caller used
whenever a block exceeded the native kernel's 1024-column launch width.  The
candidate arm is the shipped ``column_feedback`` op, which consumes wide
blocks in consecutive 1024-column chunks inside the CUDA launcher.  Both arms
run in one process through ``scripts.bench_ab.py``; peak memory is the CUDA
allocator peak above the already-allocated inputs and work tensors.
"""

from __future__ import annotations

import argparse

import torch

from gptqmodel.utils import twla_feedback
from scripts.bench_ab import ab


_MIB = 1024 * 1024
_DEFAULT_SHAPES = (
    (2048, 4096, 2048),
    (4096, 4096, 2048),
    (4096, 2048, 1024),
    (2048, 2048, 1024),
)


def _build(rows: int, columns: int, end: int, device: torch.device):
    generator = torch.Generator().manual_seed(20261230 + rows + columns)
    original = (torch.randn(rows, columns, generator=generator) * 0.1).to(device)
    recon = (torch.randn(rows, end, generator=generator) * 0.1).to(device)
    matrix = (torch.randn(columns, columns, generator=generator) / columns**0.5).to(device)
    hessian = matrix @ matrix.t() + torch.eye(columns, device=device)
    hinv = torch.linalg.cholesky(
        torch.cholesky_inverse(torch.linalg.cholesky(hessian)), upper=True
    )
    for column in range(0, columns, 17):
        hinv[column, column] = 0.0 if column % 2 == 0 else float("nan")
    return original, recon, hinv


def _legacy_feedback(work, recon, hinv, end: int) -> None:
    """Pre-change Torch fallback: one full-rank product per block column."""

    columns = work.shape[1]
    diagonal = hinv.diagonal()
    valid = torch.isfinite(diagonal) & (diagonal != 0)
    for column in range(end):
        if not valid[column]:
            continue
        error = (work[:, column] - recon[:, column]) / hinv[column, column]
        if column + 1 < end:
            work[:, column + 1 : end] -= (
                error[:, None] * hinv[column, column + 1 : end][None, :]
            )
        if end < columns:
            work[:, end:] -= error[:, None] * hinv[column, end:][None, :]


def _peak_bytes(fn) -> int:
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    return peak


def _run_shape(
    device: torch.device,
    rows: int,
    columns: int,
    end: int,
    rounds: int,
    iters: int,
) -> None:
    original, recon, hinv = _build(rows, columns, end, device)
    work = original.clone()
    ops = twla_feedback.column_feedback_ops(device)
    if ops is None:
        raise SystemExit("TWLA native feedback extension is unavailable")

    def legacy():
        work.copy_(original)
        _legacy_feedback(work, recon, hinv, end)

    def candidate():
        work.copy_(original)
        ops.column_feedback(work, recon, hinv, 0, end)

    legacy()
    expected = work[:, end:].clone()
    candidate()
    actual = work[:, end:].clone()
    if not torch.equal(expected, actual):
        raise SystemExit(
            f"rows={rows} columns={columns} end={end}: candidate differs from baseline"
        )
    del expected, actual

    before = _peak_bytes(legacy)
    after = _peak_bytes(candidate)
    result = ab(
        legacy,
        candidate,
        rounds=rounds,
        iters=iters,
        warmup=1,
        warm_gpu_seconds=0.5,
        sync=torch.cuda.synchronize,
    )
    print(
        f"rows={rows:5d} columns={columns:5d} end={end:5d} "
        f"peak_before={before / _MIB:7.1f} MiB "
        f"peak_after={after / _MIB:7.1f} MiB "
        f"median_before={result.baseline.median:8.3f} ms "
        f"median_after={result.candidate.median:8.3f} ms "
        f"speedup={result.speedup:5.2f}x "
        f"noise={result.noise_floor * 100:4.1f}% "
        f"verdict={result.verdict()}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument(
        "--shape",
        nargs=3,
        type=int,
        metavar=("ROWS", "COLUMNS", "END"),
        action="append",
        help="repeatable shape override",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required for the peak-allocation measurements")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    shapes = args.shape or _DEFAULT_SHAPES
    for rows, columns, end in shapes:
        _run_shape(device, rows, columns, end, args.rounds, args.iters)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
