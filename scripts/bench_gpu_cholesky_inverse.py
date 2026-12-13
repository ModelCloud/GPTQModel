#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Benchmark the resident CUDA/HIP Cholesky inverse against PyTorch."""

from __future__ import annotations

import argparse
import statistics
import time

import torch

from gptqmodel_torch.linalg._gpu_cholesky_inverse import cholesky_inverse_supported
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch


def _median_us(call, device, repeats):
    for _ in range(5):
        call()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    wall_times = []
    event_times = []
    for _ in range(7):
        torch.cuda.synchronize(device)
        before = time.perf_counter()
        start.record()
        for _ in range(repeats):
            call()
        end.record()
        end.synchronize()
        wall_times.append((time.perf_counter() - before) * 1e6 / repeats)
        event_times.append(start.elapsed_time(end) * 1e3 / repeats)
    return statistics.median(wall_times), statistics.median(event_times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--row-major", action="store_true", help="Use a contiguous row-major factor")
    parser.add_argument("--upper", action="store_true")
    parser.add_argument("--out", action="store_true", help="Reuse a preallocated output tensor")
    args = parser.parse_args()
    dtype = getattr(torch, args.dtype)
    sizes = args.sizes
    if sizes is None:
        if dtype == torch.float64:
            sizes = range(1, 33)
        else:
            sizes = [*range(256, 1025, 64), 1280, 1536, 1792, 2048, 2560, 3072, 4096, 5120, 6144, 7168, 8192]

    print(torch.cuda.get_device_name(args.device), torch.__version__, flush=True)
    print("size   rel_error    torch_us   kernel_us   wall_ratio  event_ratio", flush=True)
    with torch.cuda.device(args.device):
        generator = torch.Generator(device=args.device).manual_seed(5)
        for n in sizes:
            samples = torch.randn(n // 2, n, dtype=torch.float64, device=args.device, generator=generator)
            hessian = samples.mT @ samples + 0.02 * n * torch.eye(n, dtype=torch.float64, device=args.device)
            factor = torch.linalg.cholesky(hessian, upper=args.upper).to(dtype)
            if args.row_major:
                factor = factor.contiguous()
            output = torch.empty_like(factor) if args.out else None
            if not cholesky_inverse_supported(factor, upper=args.upper, out=output):
                print(f"{n:5d}  unsupported", flush=True)
                continue
            out = {"out": output} if output is not None else {}

            def native():
                return torch.cholesky_inverse(factor, upper=args.upper, **out)

            def custom():
                return linalg_dispatch("cholesky_inverse", factor, upper=args.upper, **out)

            reference = torch.cholesky_inverse(factor.double(), upper=args.upper)
            rel_error = ((custom().double() - reference).norm() / reference.norm()).item()
            repeats = max(4, min(64, 20000 // n))
            native_wall, native_event = _median_us(native, args.device, repeats)
            custom_wall, custom_event = _median_us(custom, args.device, repeats)
            print(
                f"{n:5d}  {rel_error:9.2e}    {native_wall:8.1f}    {custom_wall:8.1f}      "
                f"{native_wall / custom_wall:5.2f}x       {native_event / custom_event:5.2f}x",
                flush=True,
            )


if __name__ == "__main__":
    main()
