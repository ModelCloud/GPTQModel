#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure EXL3 forward peak memory and latency on synthetic packed weights.

Usage:
    /root/venv/bin/python scripts/bench_exl3_scratch.py --device cuda:1

The script builds a Q4NX projection (native GEMM path) and a 3.0 bpw EXL3
projection (torch_mode reconstruct path at rows > 32), then reports
``torch.cuda.max_memory_allocated`` deltas and median CUDA-event latency for
each row count.  Run the same script on the pre-change tree to compare.
"""

from __future__ import annotations

import argparse
import statistics

import torch

from gptqmodel.exllamav3.modules.quant.exl3 import LinearEXL3


def _projection(dim: int, *, q4nx: bool, device: torch.device, seed: int = 0):
    generator = torch.Generator(device=device).manual_seed(seed)
    trellis = torch.randint(
        0,
        65536,
        (dim // 16, dim // 16, 48),
        dtype=torch.int32,
        device=device,
        generator=generator,
    ).to(torch.int16)
    suh = torch.ones(dim, dtype=torch.half, device=device)
    svh = torch.ones(dim, dtype=torch.half, device=device)
    bias = torch.randn(dim, dtype=torch.half, device=device, generator=generator)
    marker = torch.ones(1, dtype=torch.int16, device=device) if q4nx else None
    return LinearEXL3(
        config=None,
        in_features=dim,
        out_features=dim,
        suh=suh,
        svh=svh,
        trellis=trellis,
        bias=bias,
        out_dtype=torch.float16,
        transformers_fix=True,
        key="bench",
        kernel=None,
        q4nx=marker,
    )


def _measure(fn, repeats: int = 5) -> tuple[float, float]:
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    peak_mib = (torch.cuda.max_memory_allocated() - baseline) / 2**20

    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(5):
            fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / 5)
    return peak_mib, statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dim", type=int, default=4096)
    parser.add_argument("--rows", type=int, nargs="+", default=[512, 2048, 4096])
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    q4nx = _projection(args.dim, q4nx=True, device=device)
    exl3 = _projection(args.dim, q4nx=False, device=device)

    print(f"device={device} dim={args.dim}")
    print(f"{'path':10} {'rows':6} {'peak_MiB':10} {'median_ms':10}")
    for label, projection in (("q4nx", q4nx), ("torch_mode", exl3)):
        for rows in args.rows:
            x = torch.randn(rows, args.dim, dtype=torch.float16, device=device)
            peak, median = _measure(lambda: projection.forward(x, {}))
            print(f"{label:10} {rows:6} {peak:10.1f} {median:10.3f}")


if __name__ == "__main__":
    main()
