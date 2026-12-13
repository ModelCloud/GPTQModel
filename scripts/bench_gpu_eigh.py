#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Benchmark warm native and Torch eigh on CUDA/ROCm, with resident inputs."""

import argparse
from functools import partial
from statistics import median
from time import perf_counter

import torch

from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch
from gptqmodel_torch.linalg._gpu_eigh import eigh_supported


def _measure(call, calls, samples, stream):
    for _ in range(10):
        call()
    stream.synchronize()
    wall_times = []
    stream_times = []
    for _ in range(samples):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        before = perf_counter()
        start.record()
        for _ in range(calls):
            call()
        end.record()
        end.synchronize()
        wall_times.append((perf_counter() - before) * 1e6 / calls)
        stream_times.append(start.elapsed_time(end) * 1e3 / calls)
    return median(wall_times), median(stream_times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=40)
    parser.add_argument("--samples", type=int, default=7)
    args = parser.parse_args()
    if min(args.calls, args.samples) <= 0:
        parser.error("--calls and --samples must be positive")
    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.current_stream(device)
    eigh = partial(linalg_dispatch, "eigh")
    print(f"{torch.cuda.get_device_name(device)} | torch {torch.__version__}")
    print("dtype  n  input       torch(us)  native(us)  wall ratio  stream ratio")
    for dtype in (torch.float32, torch.float64):
        for rows in range(1, 33):
            generator = torch.Generator().manual_seed(rows)
            samples = torch.randn(rows, rows, dtype=torch.float64, generator=generator)
            for kind, source in (("covariance", samples @ samples.T), ("symmetric", samples + samples.T)):
                matrix = source.to(device=device, dtype=dtype)
                if not eigh_supported(matrix):
                    continue
                native_wall, native_stream = _measure(lambda: eigh(matrix), args.calls, args.samples, stream)
                torch_wall, torch_stream = _measure(lambda: torch.linalg.eigh(matrix), args.calls, args.samples, stream)
                print(
                    f"{str(dtype).split('.')[-1]:7} {rows:2} {kind:10}"
                    f" {torch_wall:8.2f} {native_wall:10.2f}"
                    f" {torch_wall / native_wall:9.2f}x {torch_stream / native_stream:10.2f}x",
                    flush=True,
                )


if __name__ == "__main__":
    main()
