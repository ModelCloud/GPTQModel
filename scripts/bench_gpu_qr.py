#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Benchmark warmed native QR against torch.linalg.qr on the selected GPU."""

import argparse
import statistics
import time

import torch

from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch, try_gpu
from gptqmodel_torch.linalg._gpu_qr import qr_supported


SHAPES = (
    (4, 4),
    (16, 16),
    (32, 16),
    (32, 32),
    (48, 48),
    (64, 32),
    (64, 48),
    (64, 63),
    (64, 64),
    (65, 65),
    (80, 80),
    (96, 96),
    (127, 127),
    (8, 64, 64),
    (32, 64, 64),
    (128, 128),
    (8, 128, 128),
    (32, 128, 128),
    (192, 96),
    (256, 64),
    (256, 256),
    (8, 256, 256),
)
TALL_SHAPES = tuple(
    (rows, columns) if batch == 1 else (batch, rows, columns)
    for rows in (65, 96, 112, 127, 128, 129, 160, 191, 224, 256)
    for columns in (16, 32, 48, 64, 80, 96)
    if columns < rows
    for batch in (1, 2, 4, 8, 32)
)
LONG_TALL_SHAPES = tuple(
    (rows, columns) if batch == 0 else (batch, rows, columns)
    for rows in (257, 288, 336, 384, 448, 479, 512)
    for columns in (3, 8, 12, 16, 24, 32, 48, 64)
    for batch in (0, 1, 2, 3, 8, 17, 32)
)
BLOCKED_SHAPES = tuple((size, size) for size in range(160, 2561, 32))
RECTANGULAR_CASES = tuple(
    ((batch, rows, columns), mode)
    for rows in (2, 7, 16, 31, 32, 33, 48, 64)
    for columns in (32, 63, 64, 65, 96, 127, 128)
    if rows < columns
    for batch in (8, 13, 24, 32)
    for mode in ("reduced", "complete")
) + tuple(
    ((batch, rows, columns), "complete")
    for rows in (8, 32, 33, 64, 65, 96, 127, 128)
    for columns in (3, 16, 31, 32, 48, 64)
    if columns < rows
    for batch in (8, 13, 24, 32)
)


def _sample(call, iterations):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.current_stream().synchronize()
    host_start = time.perf_counter()
    start.record()
    for _ in range(iterations):
        call()
    end.record()
    end.synchronize()
    scale = 1_000 / iterations
    return start.elapsed_time(end) * scale, (time.perf_counter() - host_start) * 1_000 * scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--samples", type=int, default=5)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--blocked", action="store_true", help="Only benchmark blocked FP64 QR")
    group.add_argument("--sweep-tall", action="store_true", help="Include tall matrices through 256 rows")
    group.add_argument("--sweep-long-tall", action="store_true", help="Sweep tall matrices from 257 through 512 rows")
    group.add_argument("--sweep-rectangular", action="store_true", help="Sweep wide and complete tall batches")
    args = parser.parse_args()
    if min(args.iterations, args.samples) <= 0:
        parser.error("iterations and samples must be positive")

    torch.manual_seed(17)
    print(f"{torch.cuda.get_device_name()} | torch {torch.__version__}", flush=True)
    print("dtype shape mode torch_event_us native_event_us event_speedup torch_host_us native_host_us host_speedup")
    shapes = SHAPES
    if args.blocked:
        shapes = BLOCKED_SHAPES
    elif args.sweep_tall:
        shapes = tuple(dict.fromkeys(SHAPES + TALL_SHAPES))
    elif args.sweep_long_tall:
        shapes = LONG_TALL_SHAPES
    cases = RECTANGULAR_CASES if args.sweep_rectangular else tuple((shape, "reduced") for shape in shapes)
    for dtype in (torch.float32, torch.float64):
        for shape, mode in cases:
            matrix = torch.randn(shape, dtype=dtype, device="cuda")
            if not qr_supported(matrix, mode):
                continue
            if try_gpu("qr", matrix, mode) is None:
                raise RuntimeError(f"Native QR unavailable for {dtype} {shape} {mode}")
            calls = (lambda: torch.linalg.qr(matrix, mode), lambda: linalg_dispatch("qr", matrix, mode))
            for call in calls:
                for _ in range(5):
                    call()
            samples = [[], []]
            for sample in range(args.samples):
                for index in (0, 1) if sample % 2 == 0 else (1, 0):
                    samples[index].append(_sample(calls[index], args.iterations))
            (torch_event, torch_host), (native_event, native_host) = (
                tuple(statistics.median(column) for column in zip(*measurements)) for measurements in samples
            )
            print(
                f"{dtype} {shape} {mode} {torch_event:.2f} {native_event:.2f} {torch_event/native_event:.2f}x "
                f"{torch_host:.2f} {native_host:.2f} {torch_host/native_host:.2f}x",
                flush=True,
            )


if __name__ == "__main__":
    main()
