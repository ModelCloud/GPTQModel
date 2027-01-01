#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure Qronos solve peak memory and alternating latency A/B.

The baseline arm reproduces the previous full-plane output allocation in this
process; the candidate arm calls the installed ``qronos_solve``. Peak memory is
the live-storage peak on CPU and the synchronized ``max_memory_allocated``
delta on CUDA; latency uses ``scripts/bench_ab.py`` with alternating arm order.

Run on an idle device:

    PYTHONPATH=. python scripts/bench_qronos_solve_ab.py --device cuda:0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile


try:
    from scripts.bench_ab import ab, format_result, self_check
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result, self_check

from gptqmodel.quantization import qronos as qronos_mod
from gptqmodel.quantization.qronos import qronos_solve


MIB = 1 << 20


def _make_inputs(rows, cols, device, *, with_delta, dtype=torch.float32):
    generator = torch.Generator().manual_seed(7)
    a = torch.randn((cols, cols), generator=generator, dtype=dtype)
    hessian = (a.T @ a) / cols + torch.eye(cols, dtype=dtype)
    factor = torch.linalg.cholesky(torch.linalg.inv(hessian)).T
    delta = 0.05 * torch.randn((cols, cols), generator=generator, dtype=dtype) if with_delta else None
    weight = torch.randn((rows, cols), generator=generator, dtype=dtype)
    tensors = [weight, hessian, factor] + ([delta] if delta is not None else [])
    tensors = [tensor.to(device=device) for tensor in tensors]
    if with_delta:
        return tensors[0], tensors[1], tensors[3], tensors[2]
    return tensors[0], tensors[1], None, tensors[2]


def _quantize(values):
    return torch.round(values).clamp(-2, 2)


def _baseline_solve(weight, hessian, delta, damping, factor, quantize_column):
    weight_work, h00, delta_work, factor_work = qronos_mod._prepare_inputs(
        weight, hessian, delta, damping, factor
    )
    rows, columns = weight_work.shape
    q_col, tail = qronos_mod._solve_first_column(
        weight_work, h00, delta_work, factor_work, quantize_column, update_weight=False
    )
    weight_work[:, 1:] = tail
    del tail
    quantized = torch.empty_like(weight_work)
    quantized[:, 0] = q_col
    for column in range(1, columns):
        q_col = qronos_mod._quantize_column(quantize_column, weight_work[:, column], rows)
        quantized[:, column] = q_col
        if column + 1 < columns:
            error = weight_work[:, column] - q_col
            scale = error / factor_work[column, column]
            width = columns - column - 1
            tile_rows = max(1, qronos_mod._TAIL_TILE_ELEMENTS // width)
            for start in range(0, rows, tile_rows):
                end = min(start + tile_rows, rows)
                weight_work[start:end, column + 1 :].sub_(
                    scale[start:end].unsqueeze(1) * factor_work[column, column + 1 :].unsqueeze(0)
                )
    return quantized


def _peak(device, fn):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        result = fn()
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline
        del result
        return peak
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        result = fn()
    del result
    events = [event for event in prof.events() if event.self_cpu_memory_usage != 0]
    events.sort(key=lambda event: (event.time_range.start, event.time_range.end))
    live = peak = 0
    for event in events:
        live += event.self_cpu_memory_usage
        peak = max(peak, live)
    return peak


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=4)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    shapes = [(16384, 128)] if device.type == "cpu" else [(16384, 128), (4096, 1024)]
    for rows, cols in shapes:
        for with_delta in (False, True):
            weight, hessian, delta, factor = _make_inputs(rows, cols, device, with_delta=with_delta)

            def old():
                return _baseline_solve(weight, hessian, delta, 0.0, factor, _quantize)

            def new():
                return qronos_solve(weight, hessian, delta, 0.0, factor, _quantize)

            old()
            new()
            if args.self_check:
                result = self_check(new, rounds=args.rounds, iters=args.iters, warm_gpu_seconds=0)
                label = "self-check"
            else:
                result = ab(old, new, rounds=args.rounds, iters=args.iters, warm_gpu_seconds=0)
                label = f"delta={with_delta} {rows}x{cols}"
            old_peak = _peak(device, old)
            new_peak = _peak(device, new)
            print(
                f"{label}: peak {old_peak / MIB:.3f} -> {new_peak / MIB:.3f} MiB | "
                + format_result("latency", result),
                flush=True,
            )


if __name__ == "__main__":
    main()
