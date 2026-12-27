# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Benchmark the NF28/NF57 CUDA kernels on an NVIDIA GPU.

Reports decode bandwidth, fused tiled-GEMV TFLOPS for each tile height, the
decode-to-dense + cuBLAS ``fast`` path, and a dense torch GEMM baseline on the
same device.

    python scripts/bench_nfx_cuda.py --device 0
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gptqmodel_nfx import cuda as nfx_cuda  # noqa: E402
from gptqmodel_nfx import format_for  # noqa: E402


DEFAULT_DECODE = ((1024, 1024), (4096, 4096), (8192, 8192))
DEFAULT_LINEAR = (
    (1, 4096, 4096),
    (8, 4096, 4096),
    (16, 4096, 4096),
    (32, 4096, 4096),
    (64, 4096, 4096),
    (128, 4096, 4096),
    (512, 4096, 4096),
)
MTILES = (4, 8, 16)
DTYPES = (torch.float32, torch.float64)


def bench(fn, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        best = min(best, time.perf_counter() - start)
    return best


def gbs(total_bytes: float, seconds: float) -> float:
    return total_bytes / seconds / 1e9


def tflops(m: int, n: int, k: int, seconds: float) -> float:
    return 2.0 * m * n * k / seconds / 1e12


def encode(weight: torch.Tensor):
    codec = format_for(weight.dtype)
    packed, escapes, exp_base = codec.encode(weight.detach().cpu())
    escape_dtype = torch.int32 if weight.dtype == torch.float32 else torch.int64
    return (
        packed.cuda(),
        escapes.cuda().to(escape_dtype),
        exp_base,
    )


def decode_table(device: torch.device, warmup: int, iters: int) -> None:
    print("\n## Decode")
    print("| format | N x K | time (us) | GB/s |")
    print("| --- | --- | ---: | ---: |")
    for dtype in DTYPES:
        name = "NF28" if dtype == torch.float32 else "NF57"
        elem = 4 if dtype == torch.float32 else 8
        for n, k in DEFAULT_DECODE:
            weight = torch.randn(n, k, dtype=dtype)
            packed, escapes, exp_base = encode(weight)
            decode = nfx_cuda.decode_fp32 if dtype == torch.float32 else nfx_cuda.decode_bits
            seconds = bench(lambda: decode(packed, escapes, exp_base, n, k), warmup, iters)
            total = packed.nbytes + escapes.nbytes + n * k * elem
            print(f"| {name} | {n} x {k} | {seconds * 1e6:.1f} | {gbs(total, seconds):.0f} |")


def linear_table(device: torch.device, warmup: int, iters: int) -> None:
    print("\n## Linear (fused tiled GEMV vs decode+cuBLAS vs dense torch)")
    print("| format | M | K | N | best mtile | fused us | fused TFLOPS | fast us | fast TFLOPS | dense us | dense TFLOPS |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for dtype in DTYPES:
        name = "NF28" if dtype == torch.float32 else "NF57"
        for m, k, n in DEFAULT_LINEAR:
            weight = torch.randn(n, k, dtype=dtype)
            packed, escapes, exp_base = encode(weight)
            dense_weight = weight.cuda()
            x = torch.randn(m, k, dtype=dtype, device=device)
            bias = torch.zeros(n, dtype=dtype, device=device)
            fused = {}
            for mtile in MTILES:
                fused[mtile] = bench(
                    lambda mtile=mtile: nfx_cuda._module().linear28(
                        x, packed, escapes, exp_base, bias, mtile
                    )
                    if dtype == torch.float32
                    else nfx_cuda._module().linear57(
                        x, packed, escapes, exp_base, bias, mtile
                    ),
                    warmup,
                    iters,
                )
            best_mtile = min(fused, key=fused.get)
            fused_s = fused[best_mtile]

            def fast():
                if dtype == torch.float32:
                    w = nfx_cuda.decode_fp32(packed, escapes, exp_base, n, k)
                else:
                    w = nfx_cuda.decode_bits(packed, escapes, exp_base, n, k).view(torch.float64)
                return x @ w.T + bias

            fast_s = bench(fast, warmup, iters)
            dense_s = bench(lambda: x @ dense_weight.T + bias, warmup, iters)
            print(
                f"| {name} | {m} | {k} | {n} | {best_mtile} | {fused_s * 1e6:.0f} | "
                f"{tflops(m, n, k, fused_s):.2f} | {fast_s * 1e6:.0f} | "
                f"{tflops(m, n, k, fast_s):.2f} | {dense_s * 1e6:.0f} | "
                f"{tflops(m, n, k, dense_s):.2f} |"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()

    if not nfx_cuda.available():
        print("NFX CUDA kernels are unavailable on this host", file=sys.stderr)
        return 1
    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    print(f"device: {props.name} (sm_{props.major}{props.minor})")
    decode_table(device, args.warmup, args.iters)
    linear_table(device, args.warmup, args.iters)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
