# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Per-layer benchmark for the JointQ block-coordinate local search.

The local search used to rebuild the whole-layer reconstruction for every
group, so its dequantization traffic grew with the group count. This script
times one layer pass and reports how many dequantized bytes the search moves,
which should stay independent of the number of groups.

Run on an accelerator (falls back to CPU):

    PYTHONPATH=$PWD python tests/benchmark/benchmark_jointq_local_search.py \
        --rows 1024 --columns 512 --group-sizes 32 64 128
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch

import gptqmodel.quantization.jointq as jointq


def _build_case(rows, columns, group_size, device, dtype):
    groups = columns // group_size
    g_idx = torch.arange(columns, device=device, dtype=torch.int32) // group_size
    plan = jointq._build_group_plan(g_idx, groups)
    torch.manual_seed(rows * 131 + columns * 17 + group_size)
    weight = torch.randn(rows, columns, device=device, dtype=dtype)
    hessian = torch.randn(columns, columns, device=device, dtype=dtype)
    hessian = hessian @ hessian.T + 0.5 * torch.eye(columns, device=device, dtype=dtype)
    codes = torch.randint(0, 16, (rows, columns), device=device, dtype=torch.int64)
    scales = torch.rand(rows, groups, device=device, dtype=dtype) + 0.05
    return plan, weight, hessian, codes, scales


def _run(plan, weight, hessian, codes, scales, max_passes, iteration_cap):
    return jointq._local_search(
        weight,
        hessian,
        codes.clone(),
        scales.clone(),
        plan,
        8.0,
        15,
        tolerance=1e-3,
        stall_fraction=0.1,
        active_fraction=0.1,
        re_solve_low=0.2,
        re_solve_high=0.6,
        iteration_cap=iteration_cap,
        max_passes=max_passes,
        nsamples=16,
        scale_bound=8190.0,
    )


def _measure(plan, weight, hessian, codes, scales, max_passes, iteration_cap, device, warmup, iters):
    calls = []
    original = jointq._dequantize

    def probe(codes_arg, scales_arg, zero_arg, plan_arg):
        out = original(codes_arg, scales_arg, zero_arg, plan_arg)
        calls.append((out.numel(), out.element_size()))
        return out

    try:
        for _ in range(warmup):
            _run(plan, weight, hessian, codes, scales, max_passes, iteration_cap)
        # Dequantize traffic is deterministic, so profile one representative
        # run instead of accumulating calls across the timing loop.
        jointq._dequantize = probe
        _run(plan, weight, hessian, codes, scales, max_passes, iteration_cap)
        jointq._dequantize = original
        if device.type == "cuda":
            torch.cuda.synchronize()
        timings = []
        for _ in range(iters):
            start = time.perf_counter()
            _run(plan, weight, hessian, codes, scales, max_passes, iteration_cap)
            if device.type == "cuda":
                torch.cuda.synchronize()
            timings.append(time.perf_counter() - start)
    finally:
        jointq._dequantize = original
    return statistics.median(timings), calls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--columns", type=int, default=512)
    parser.add_argument("--group-sizes", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--max-passes", type=int, default=1)
    parser.add_argument("--iteration-cap", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    full_layer = args.rows * args.columns
    print(
        f"device={device} dtype={args.dtype} rows={args.rows} columns={args.columns} "
        f"max_passes={args.max_passes}"
    )
    header = f"{'group':>6} {'groups':>6} {'dequant':>8} {'full-layer':>10} {'MB':>9} {'ms/layer':>10}"
    print(header)
    for group_size in args.group_sizes:
        plan, weight, hessian, codes, scales = _build_case(
            args.rows, args.columns, group_size, device, dtype
        )
        seconds, calls = _measure(
            plan,
            weight,
            hessian,
            codes,
            scales,
            args.max_passes,
            args.iteration_cap,
            device,
            args.warmup,
            args.iters,
        )
        full_calls = sum(1 for numel, _ in calls if numel == full_layer)
        megabytes = sum(numel * size for numel, size in calls) / 1e6
        print(
            f"{group_size:>6} {plan.num_groups:>6} {len(calls):>8} {full_calls:>10} "
            f"{megabytes:>9.1f} {seconds * 1e3:>10.2f}"
        )


if __name__ == "__main__":
    main()
