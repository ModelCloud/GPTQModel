# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Benchmark NF28/NF57 MLX Metal kernels against native MLX GEMM.

Run once per TF32 setting (the flag is read when MLX initialises):

    MLX_ENABLE_TF32=0 python scripts/bench_nfx_mlx.py
    MLX_ENABLE_TF32=1 python scripts/bench_nfx_mlx.py

TFLOPS are ``2 * M * N * K / seconds``.  Accuracy is measured against an
exact CPU fp64 reference; for NF28 the native Metal fp32 result is also
compared to that reference.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gptqmodel_nfx.mlx import MlxNF28Linear, MlxNF57Linear  # noqa: E402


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
    best = float("inf")
    for _ in range(iters):
        start = time.perf_counter()
        mx.eval(fn())
        best = min(best, time.perf_counter() - start)
    return best


def bench_pair(fn_a, fn_b, warmup: int, iters: int) -> tuple[float, float]:
    """Time two callables interleaved so both see the same GPU clock state."""

    for _ in range(warmup):
        mx.eval(fn_a())
        mx.eval(fn_b())
    best_a = best_b = float("inf")
    for _ in range(iters):
        start = time.perf_counter()
        mx.eval(fn_a())
        best_a = min(best_a, time.perf_counter() - start)
        start = time.perf_counter()
        mx.eval(fn_b())
        best_b = min(best_b, time.perf_counter() - start)
    return best_a, best_b


def tflops(m: int, n: int, k: int, seconds: float) -> float:
    return 2.0 * m * n * k / seconds / 1e12


def gbs(total_bytes: float, seconds: float) -> float:
    return total_bytes / seconds / 1e9


def bytes_fp32(m: int, n: int, k: int) -> float:
    return (n * k + m * k + m * n) * 4.0


def bytes_nf28(m: int, n: int, k: int) -> float:
    return (n * k + m * k) * 4.0 + m * n * 4.0


def bytes_nf57_exact(m: int, n: int, k: int) -> float:
    # 2-limb exact path: 2 fp32 limbs per value.
    return (n * k + m * k) * 8.0 + m * n * 8.0


def bytes_nf57_fast(m: int, n: int, k: int) -> float:
    return 6.0 * ((n * k + m * k) * 4.0 + m * n * 4.0)


def bytes_fp64(m: int, n: int, k: int) -> float:
    return (n * k + m * k + m * n) * 8.0


def errors(actual: np.ndarray, reference: np.ndarray) -> tuple[float, float]:
    diff = np.abs(actual - reference)
    scale = np.maximum(np.abs(reference), 1e-30)
    return float(diff.max()), float((diff / scale).max())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--shapes", default="")
    args = parser.parse_args()
    shapes = DEFAULT_SHAPES
    if args.shapes:
        shapes = tuple(tuple(int(v) for v in item.split(",")) for item in args.shapes.split(";"))

    tf32 = os.environ.get("MLX_ENABLE_TF32", "unset")
    print(f"# MLX_ENABLE_TF32={tf32}  device={mx.default_device()}")
    if tf32 == "1":
        print("# note: with TF32 on, NF57 fast falls back to the exact GEMV,")
        print("#       and NF28 falls back to the exact fp32 GEMV.")

    # Ramp the GPU clock before timing so the first measured path is not
    # penalised relative to later ones.
    warm = mx.random.normal((2048, 2048)).astype(mx.float32)
    for _ in range(20):
        mx.eval(warm @ warm.T)

    nf28_rows = []
    nf57_rows = []
    for m, k, n in shapes:
        torch.manual_seed(0)
        w32 = torch.randn(n, k, dtype=torch.float32)
        x32 = torch.randn(m, k, dtype=torch.float32)
        b32 = torch.randn(n, dtype=torch.float32)
        ref32 = (x32.double() @ w32.double().T + b32.double()).numpy()

        l28 = MlxNF28Linear.from_torch(w32, b32)
        a28 = mx.array(x32.numpy())
        b28 = mx.array(w32.numpy())
        t28, t_metal32 = bench_pair(
            lambda: l28(a28), lambda: a28 @ b28.T + b32.numpy(), args.warmup, args.iters
        )
        y28 = np.array(l28(a28))
        y_metal32 = np.array(a28 @ b28.T + b32.numpy())
        nf28_rows.append(
            (
                m, k, n,
                tflops(m, n, k, t28), gbs(bytes_nf28(m, n, k), t28),
                tflops(m, n, k, t_metal32), gbs(bytes_fp32(m, n, k), t_metal32),
                *errors(y28, ref32), *errors(y_metal32, ref32),
            )
        )

        w64 = w32.double()
        x64 = x32.double()
        b64 = b32.double()
        l57 = MlxNF57Linear.from_torch(w64, b64)
        a57 = mx.array(x64.numpy(), dtype=mx.float64)
        b57 = mx.array(w64.numpy(), dtype=mx.float64)
        t57e = bench(lambda: l57(a57, backend="gpu"), args.warmup, max(1, args.iters // 2))
        t57a = bench(lambda: l57(a57), args.warmup, max(1, args.iters // 2))
        t57f = bench(lambda: l57(a57, fast=True), args.warmup, args.iters)
        with mx.stream(mx.cpu):
            t64 = bench(lambda: a57 @ b57.T + b64.numpy(), args.warmup, max(1, args.iters // 2))
            y64 = np.array(a57 @ b57.T + b64.numpy())
        y57e = np.array(l57(a57, backend="gpu"))
        y57f = np.array(l57(a57, fast=True))
        nf57_rows.append(
            (
                m, k, n,
                tflops(m, n, k, t57e), gbs(bytes_nf57_exact(m, n, k), t57e),
                tflops(m, n, k, t57a),
                # With TF32 on, `fast` runs the exact GEMV, so count its bytes.
                tflops(m, n, k, t57f),
                gbs(bytes_nf57_exact(m, n, k) if tf32 == "1" else bytes_nf57_fast(m, n, k), t57f),
                tflops(m, n, k, t64), gbs(bytes_fp64(m, n, k), t64),
                *errors(y57e, y64), *errors(y57f, y64),
            )
        )

    print("\n## NF28 (FP32)")
    print(
        f"{'M':>5} {'K':>6} {'N':>6} {'NF28':>9} {'NF28':>9} {'Metal fp32':>11} {'Metal fp32':>11} "
        f"{'NF28 abs':>10} {'NF28 rel':>10} {'fp32 abs':>10} {'fp32 rel':>10}"
    )
    print(
        f"{'':>5} {'':>6} {'':>6} {'TFLOPS':>9} {'GB/s':>9} {'TFLOPS':>11} {'GB/s':>11} "
        f"{'err':>10} {'err':>10} {'err':>10} {'err':>10}"
    )
    for r in nf28_rows:
        print(
            f"{r[0]:>5} {r[1]:>6} {r[2]:>6} {r[3]:>9.3f} {r[4]:>9.1f} "
            f"{r[5]:>11.3f} {r[6]:>11.1f} "
            f"{r[7]:>10.2e} {r[8]:>10.2e} {r[9]:>10.2e}  {r[10]:>10.2e}"
        )

    print("\n## NF57 (FP64)")
    print(
        f"{'M':>5} {'K':>6} {'N':>6} {'exact':>9} {'exact':>9} {'auto':>9} {'fast':>9} {'fast':>9} "
        f"{'CPU fp64':>10} {'CPU fp64':>10} "
        f"{'exact abs':>10} {'exact rel':>10} {'fast abs':>9} {'fast rel':>9}"
    )
    print(
        f"{'':>5} {'':>6} {'':>6} {'TFLOPS':>9} {'GB/s':>9} {'TFLOPS':>9} {'TFLOPS':>9} {'GB/s':>9} "
        f"{'TFLOPS':>10} {'GB/s':>10} "
        f"{'err':>10} {'err':>10} {'err':>9} {'err':>9}"
    )
    for r in nf57_rows:
        print(
            f"{r[0]:>5} {r[1]:>6} {r[2]:>6} {r[3]:>9.3f} {r[4]:>9.1f} "
            f"{r[5]:>9.3f} {r[6]:>9.3f} {r[7]:>9.1f} {r[8]:>10.3f} {r[9]:>10.1f} "
            f"{r[10]:>10.2e}  {r[11]:>10.2e}  {r[12]:>9.2e}  {r[13]:>9.2e}"
        )


if __name__ == "__main__":
    main()
