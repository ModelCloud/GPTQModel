# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare warmed CUDA/HIP SVD and pseudoinverse with torch.linalg."""

import argparse
import statistics
import time
from functools import partial

import torch

from gptqmodel_torch.linalg import _gpu_svd
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch


def _measure(call, iterations):
    for _ in range(5):
        call()
    stream = torch.cuda.current_stream()
    stream.synchronize()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start = time.perf_counter()
    start_event.record()
    for _ in range(iterations):
        call()
    end_event.record()
    end_event.synchronize()
    return start_event.elapsed_time(end_event) * 1e3 / iterations, (time.perf_counter() - start) * 1e6 / iterations


def _summary(call, samples, iterations):
    return tuple(statistics.median(points) for points in zip(*(_measure(call, iterations) for _ in range(samples))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", default="svd", choices=("svd", "pinv"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--low-rank", action="store_true")
    sweep = parser.add_mutually_exclusive_group()
    sweep.add_argument("--sweep-small-batches", action="store_true",
                       help="Sweep rectangular inputs in both orientations at batches 1 through 7")
    sweep.add_argument("--sweep-long-rectangular", action="store_true",
                       help="Sweep long dimensions 129 through 256 in both orientations")
    sweep.add_argument("--sweep-compact", action="store_true",
                       help="Sweep small orders and square or near-square head batches")
    sweep.add_argument("--sweep-narrow-rectangular", action="store_true",
                       help="Sweep low-batch rectangles with a long dimension of 33 through 128")
    args = parser.parse_args()
    torch.manual_seed(17)
    dtype = getattr(torch, args.dtype)
    if args.op == "svd":
        supported = partial(_gpu_svd.svd_supported, full_matrices=False)
        native_op = partial(linalg_dispatch, "svd", full_matrices=False)
        baseline_op = partial(torch.linalg.svd, full_matrices=False)
    else:
        supported = _gpu_svd.pinv_supported
        native_op = partial(linalg_dispatch, "pinv")
        baseline_op = torch.linalg.pinv
    with torch.cuda.device(args.device):
        print(f"{torch.cuda.get_device_name()}  Torch {torch.__version__}  {args.dtype}")
        print(f"{'batch':>5} {'m':>4} {'n':>4} {'event us':>10} {'torch us':>10} {'speedup':>8} "
              f"{'wall us':>10} {'torch us':>10} {'speedup':>8}")
        cases = (
            (1, 4, 3), (1, 8, 8), (16, 16, 8), (128, 8, 8), (16, 32, 64), (16, 64, 32),
            (8, 64, 64), (8, 128, 128), (16, 128, 128), (32, 128, 128),
        )
        if args.sweep_small_batches:
            cases = (
                (batch, rows, cols)
                for long in (48, 49, 56, 64, 72, 80, 96, 112, 128)
                for short in (16, 24, 32)
                for rows, cols in ((long, short), (short, long))
                for batch in range(1, 8)
            )
        elif args.sweep_long_rectangular:
            cases = (
                (batch, rows, cols)
                for long in (129, 137, 144, 151, 160, 176, 191, 192, 207, 224, 239, 256)
                for short in (1, 4, 8, 12, 16, 17, 20, 24, 25, 28, 32)
                for rows, cols in ((long, short), (short, long))
                for batch in (0, 1, 2, 3, 4, 7, 16, 32)
            )
        elif args.sweep_compact:
            cases = (
                (batch, short, order) if transposed else (batch, order, short)
                for order in (1, 2, 4, 7, 8, 9, 12, 16, 17, 24, 31, 32, 33, 48, 49, 56, 63, 64, 72, 80, 96, 112, 128)
                for short in sorted({order, max(1, order - 3), min(8, order)})
                for transposed in ((False,) if order == short else (False, True))
                for batch in ((0, 1, 2, 4, 8, 16, 32, 64, 128) if order <= 32 else (4, 7, 8, 12, 16, 24, 32))
            )
        elif args.sweep_narrow_rectangular:
            cases = (
                (batch, rows, cols)
                for long in (33, 34, 41, 47, 48, 49, 55, 63, 64, 65, 72, 80, 95, 96, 97, 112, 127, 128)
                for short in range(1, 33 if torch.version.hip else 17)
                for rows, cols in ((long, short), (short, long))
                for batch in (0, 1, 2, 3, 4, 5, 6, 7)
            )
        sweep_enabled = (
            args.sweep_small_batches or args.sweep_long_rectangular or args.sweep_compact or args.sweep_narrow_rectangular
        )
        for batch, rows, cols in cases:
            unbatched = batch == 0 or (batch == 1 and not sweep_enabled)
            shape = (rows, cols) if unbatched else (batch, rows, cols)
            matrix = torch.randn(shape, device=args.device, dtype=dtype)
            if args.low_rank:
                rank = min(rows, cols) // 2
                matrix = matrix[..., :rank] @ torch.randn((rank, cols), device=args.device, dtype=dtype)
            if not supported(matrix):
                continue
            native = partial(native_op, matrix)
            baseline = partial(baseline_op, matrix)
            event, wall = _summary(native, args.samples, args.iterations)
            baseline_event, baseline_wall = _summary(baseline, args.samples, args.iterations)
            print(f"{batch:5} {rows:4} {cols:4} {event:10.2f} {baseline_event:10.2f} {baseline_event / event:8.2f} "
                  f"{wall:10.2f} {baseline_wall:10.2f} {baseline_wall / wall:8.2f}", flush=True)


if __name__ == "__main__":
    main()
