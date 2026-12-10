# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Benchmark NF28/NF57 MLX Metal kernels against native MLX GEMM.

Run with TF32 disabled so the native fp32 GEMM is a fair, accurate baseline:

    MLX_ENABLE_TF32=0 python scripts/bench_nfx_mlx.py

TFLOPS are ``2 * M * N * K / seconds``.  NF57 ``exact`` is the
double-double GEMV; ``fast`` is the six-limb fp32 GEMM path (fp32-level
accuracy, not fp64).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mlx.core as mx
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nfx.mlx import MlxNF28Linear, MlxNF57Linear  # noqa: E402


DEFAULT_SHAPES = (
    (1, 1024, 1024),
    (1, 4096, 4096),
    (8, 1024, 1024),
    (32, 1024, 1024),
    (128, 1024, 1024),
    (128, 4096, 4096),
)


def bench(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        mx.eval(fn())
    start = time.perf_counter()
    for _ in range(iters):
        mx.eval(fn())
    return (time.perf_counter() - start) / iters


def tflops(m: int, n: int, k: int, seconds: float) -> float:
    return 2.0 * m * n * k / seconds / 1e12


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--shapes", default="")
    args = parser.parse_args()
    shapes = DEFAULT_SHAPES
    if args.shapes:
        shapes = tuple(tuple(int(v) for v in item.split(",")) for item in args.shapes.split(";"))

    print(f"{'M':>5} {'K':>6} {'N':>6} {'NF28':>10} {'fp32':>10} {'NF57ex':>10} {'NF57fast':>10} {'fp32':>10} {'fp64cpu':>10}")
    for m, k, n in shapes:
        torch.manual_seed(0)
        w28 = torch.randn(n, k, dtype=torch.float32)
        x28 = torch.randn(m, k, dtype=torch.float32)
        l28 = MlxNF28Linear.from_torch(w28)
        a28 = mx.array(x28.numpy())
        b28 = mx.array(w28.numpy())
        t28 = bench(lambda: l28(a28), args.warmup, args.iters)
        t32 = bench(lambda: a28 @ b28.T, args.warmup, args.iters)

        w57 = w28.double()
        x57 = x28.double()
        l57 = MlxNF57Linear.from_torch(w57)
        a57 = mx.array(x57.numpy(), dtype=mx.float64)
        b57 = mx.array(w57.numpy(), dtype=mx.float64)
        t57e = bench(lambda: l57(a57), args.warmup, max(1, args.iters // 2))
        t57f = bench(lambda: l57(a57, fast=True), args.warmup, args.iters)
        with mx.stream(mx.cpu):
            t64 = bench(lambda: a57 @ b57.T, args.warmup, max(1, args.iters // 2))

        print(
            f"{m:>5} {k:>6} {n:>6} "
            f"{tflops(m, n, k, t28):>10.3f} {tflops(m, n, k, t32):>10.3f} "
            f"{tflops(m, n, k, t57e):>10.3f} {tflops(m, n, k, t57f):>10.3f} "
            f"{tflops(m, n, k, t32):>10.3f} {tflops(m, n, k, t64):>10.3f}"
        )


if __name__ == "__main__":
    main()
