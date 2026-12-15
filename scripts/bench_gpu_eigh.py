#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Benchmark warm native and Torch eigh on CUDA/ROCm, with resident inputs."""

import argparse
from functools import partial
from statistics import median
from time import perf_counter

import torch

from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch, try_gpu
from gptqmodel_torch.linalg._gpu_eigh import eigh_supported


def _measure(native, reference, calls, samples, stream):
    functions = (native, reference)
    for call in functions:
        for _ in range(10):
            call()
    stream.synchronize()
    wall_times = ([], [])
    stream_times = ([], [])
    for sample in range(samples):
        for offset in range(len(functions)):
            index = (sample + offset) % len(functions)
            call = functions[index]
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            before = perf_counter()
            start.record()
            for _ in range(calls):
                call()
            end.record()
            end.synchronize()
            wall_times[index].append((perf_counter() - before) * 1e6 / calls)
            stream_times[index].append(start.elapsed_time(end) * 1e3 / calls)
    return tuple((median(wall), median(elapsed)) for wall, elapsed in zip(wall_times, stream_times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=40)
    parser.add_argument("--samples", type=int, default=7)
    batch_modes = parser.add_mutually_exclusive_group()
    batch_modes.add_argument("--sweep-batches", action="store_true", help="Include batched inputs through 64 systems")
    batch_modes.add_argument(
        "--sweep-wide-batches", action="store_true", help="Sweep measured wide batches above 64 systems"
    )
    batch_modes.add_argument("--sweep-rank-four", action="store_true", help="Sweep independent batch and head dimensions")
    parser.add_argument("--triangle", choices=("L", "U"), default="L")
    parser.add_argument(
        "--matrix", choices=("all", "covariance", "symmetric", "diagonal", "clustered", "rank-deficient"), default="all"
    )
    parser.add_argument("--strided", action="store_true", help="Use padded views with a non-unit stride")
    args = parser.parse_args()
    if min(args.calls, args.samples) <= 0:
        parser.error("--calls and --samples must be positive")
    device = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.current_stream(device)
    eigh = partial(linalg_dispatch, "eigh", UPLO=args.triangle)
    print(f"{torch.cuda.get_device_name(device)} | torch {torch.__version__}")
    print("dtype  n  batch       input       torch(us)  native(us)  wall ratio  stream ratio")
    if args.sweep_rank_four:
        batch_shapes = (
            (1, 1),
            (1, 8),
            (1, 16),
            (1, 48),
            (2, 8),
            (2, 32),
            (3, 13),
            (4, 32),
            (4, 64),
            (8, 32),
            (1, 512),
            (1, 2048),
            (1, 8192),
            (1, 32768),
        )
        dtypes = (torch.float32,)
        sizes = range(2, 33)
    else:
        if args.sweep_wide_batches:
            batch_shapes = ((65,), (128,), (512,), (2048,), (8192,), (32768,))
            sizes = (2, 3, 4, 6, 8, 9, 12, 13, 16, 17, 22, 23, 32, 33, 44, 45, 46, 47, 48)
        elif args.sweep_batches:
            batch_shapes = ((1,), (2,), (5,), (8,), (15,), (16,), (17,), (32,), (64,))
            sizes = range(1, 49)
        else:
            batch_shapes = ((),)
            sizes = range(1, 49)
        dtypes = (torch.float32, torch.float64)
    for dtype in dtypes:
        for rows in sizes:
            generator = torch.Generator().manual_seed(rows)
            for batch_shape in batch_shapes:
                shape = (*batch_shape, rows, rows)
                probe = torch.empty((rows, rows), dtype=dtype, device=device).expand(shape)
                if not eigh_supported(probe, UPLO=args.triangle):
                    continue
                if args.sweep_wide_batches and torch.Size(shape).numel() * 8 > (256 << 20):
                    continue
                samples = torch.randn(shape, dtype=torch.float64, generator=generator)
                inputs = {
                    "covariance": samples @ samples.mT,
                    "symmetric": samples + samples.mT,
                    "diagonal": torch.diag_embed(samples.diagonal(dim1=-2, dim2=-1)),
                }
                if args.matrix in ("all", "rank-deficient"):
                    low_rank = samples[..., :max(rows // 4, 1)]
                    inputs["rank-deficient"] = low_rank @ low_rank.mT
                if args.matrix in ("all", "clustered"):
                    basis = torch.linalg.qr(samples).Q
                    levels = torch.linspace(1e-7, 1.0, rows, dtype=torch.float64)
                    levels[::3] = 0.5
                    inputs["clustered"] = (basis * levels) @ basis.mT
                for kind, source in inputs.items():
                    if args.matrix not in ("all", kind):
                        continue
                    matrix = source.to(device=device, dtype=dtype)
                    unused = torch.ones(rows, rows, dtype=torch.bool, device=device)
                    unused = unused.triu(1) if args.triangle == "L" else unused.tril(-1)
                    matrix.masked_fill_(unused, float("nan"))
                    if args.strided:
                        if args.sweep_rank_four:
                            batch, heads = batch_shape
                            storage = torch.empty((batch * 2, heads * 3, rows * 2, rows * 3), dtype=dtype, device=device)
                            view = storage[::2, ::3, ::2, ::3]
                        else:
                            storage = torch.empty((*batch_shape, rows * 2, rows * 3), dtype=dtype, device=device)
                            view = storage[..., ::2, ::3]
                        view.copy_(matrix)
                        matrix = view
                    if try_gpu("eigh", matrix, UPLO=args.triangle) is None:
                        raise RuntimeError(f"native eigh could not load on {device}")
                    elements = torch.Size(shape).numel()
                    calls = max(1, min(args.calls, int(2_000_000 / elements)))
                    samples = args.samples if elements <= 4_000_000 else min(args.samples, 3)
                    (native_wall, native_stream), (torch_wall, torch_stream) = _measure(
                        lambda: eigh(matrix),
                        lambda: torch.linalg.eigh(matrix, UPLO=args.triangle),
                        calls,
                        samples,
                        stream,
                    )
                    print(
                        f"{str(dtype).split('.')[-1]:7} {rows:2} {str(batch_shape):11} {kind:14}"
                        f" {torch_wall:8.2f} {native_wall:10.2f}"
                        f" {torch_wall / native_wall:9.2f}x {torch_stream / native_stream:10.2f}x",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
