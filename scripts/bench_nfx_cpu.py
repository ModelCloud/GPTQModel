# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Benchmark NF28/NF57 CPU decode bandwidth and linear throughput.

Usage:
    PYTHONPATH=. python scripts/bench_nfx_cpu.py [--dtype fp32|fp64] [--iters N]
"""

from __future__ import annotations

import argparse
import time

import torch

from gptqmodel_nfx import cpu


SHAPES = (
    (1, 4096, 4096),
    (8, 4096, 4096),
    (64, 4096, 4096),
    (256, 2048, 2048),
    (1024, 1024, 1024),
)


def _time(fn, iters: int) -> float:
    for _ in range(3):
        fn()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - start) / iters


def bench_decode(dtype: torch.dtype, iters: int, force_scalar: bool) -> None:
    n, k = 4096, 4096
    weight = torch.randn(n, k, dtype=dtype)
    layer = cpu.NfxCpuLinear.from_weight(weight, force_scalar=force_scalar)
    out_bytes = n * k * weight.element_size()
    packed_bytes = layer.packed.numel() + layer.escapes.numel() * weight.element_size()
    elapsed = _time(layer.decode, iters)
    gbps = (packed_bytes + out_bytes) / elapsed / 1e9
    print(f"decode {str(dtype).replace('torch.', '')}: {gbps:8.2f} GB/s  ({elapsed * 1e3:7.2f} ms)")


def bench_linear(dtype: torch.dtype, iters: int, force_scalar: bool) -> None:
    print(f"linear {str(dtype).replace('torch.', '')}")
    print(f"{'M':>6} {'K':>6} {'N':>6} {'NFX ms':>10} {'dense ms':>10} {'TFLOPS':>10}")
    for m, k, n in SHAPES:
        weight = torch.randn(n, k, dtype=dtype)
        bias = torch.randn(n, dtype=dtype)
        x = torch.randn(m, k, dtype=dtype)
        layer = cpu.NfxCpuLinear.from_weight(weight, bias, force_scalar=force_scalar)
        elapsed = _time(lambda: layer(x), iters)
        dense = _time(lambda: torch.nn.functional.linear(x, weight, bias), iters)
        tflops = 2.0 * m * n * k / elapsed / 1e12
        print(f"{m:6d} {k:6d} {n:6d} {elapsed * 1e3:10.2f} {dense * 1e3:10.2f} {tflops:10.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=("fp32", "fp64", "both"), default="both")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--force-scalar", action="store_true", help="use the portable unpacker")
    args = parser.parse_args()
    if args.iters < 1:
        parser.error("--iters must be positive")
    torch.manual_seed(0)

    if not cpu.available():
        raise SystemExit("CPU extension toolchain is unavailable")
    cpu.load()

    dtypes = []
    if args.dtype in ("fp32", "both"):
        dtypes.append(torch.float32)
    if args.dtype in ("fp64", "both"):
        dtypes.append(torch.float64)

    for dtype in dtypes:
        bench_decode(dtype, args.iters, args.force_scalar)
        bench_linear(dtype, args.iters, args.force_scalar)
        print()


if __name__ == "__main__":
    main()
