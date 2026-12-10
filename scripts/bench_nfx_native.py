# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Benchmark resident NFX inference and dense PyTorch on the same device.

Examples (from the checkout):
    PYTHONPATH=. python scripts/bench_nfx_native.py cuda --device-index 0 --rows 1 64 256
    PYTHONPATH=. python scripts/bench_nfx_native.py hip --k 8192 --n 8192 --rows 1 --variants
    PYTHONPATH=. python scripts/bench_nfx_native.py cpu --threads 4 --cpu-list 0 1 2 3

Logical GB/s counts one read of each input (including packed weights and
escapes) and one output write. Cached reads and transient decode buffers can
make this differ from DRAM bandwidth. Packing, JIT and accuracy checks are untimed.
"""

from __future__ import annotations

import argparse
import decimal
import os
import statistics
import time
from functools import partial

import torch
from torch.nn import functional as F

from gptqmodel_nfx import cpu, cuda, hip
from gptqmodel_nfx.device import pack_native_weight


def elapsed(fn, device, warmup, samples, iters):
    for _ in range(warmup):
        fn()
    times = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for _ in range(samples):
            start.record()
            for _ in range(iters):
                fn()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 1e-3)
    else:
        for _ in range(samples):
            start = time.perf_counter()
            for _ in range(iters):
                fn()
            times.append(time.perf_counter() - start)
    return statistics.median(times) / iters


def interleaved_cpu_times(paths, warmup, samples, iters):
    """Rotate which path runs first to distribute thermal and scheduling effects."""
    times = [[] for _ in paths]
    for round_index in range(warmup + samples):
        for offset in range(len(paths)):
            index = (round_index + offset) % len(paths)
            fn = paths[index][1]
            start = time.perf_counter()
            for _ in range(iters):
                fn()
            duration = (time.perf_counter() - start) / iters
            if round_index >= warmup:
                times[index].append(duration)
    return [statistics.median(measurements) for measurements in times]


def sampled_reference(x, w, bias, count):
    # Repeatable positions for a separate, higher-precision check of CPU FP64 itself.
    positions = list(dict.fromkeys((17 * i % len(x), (503 * i + 5) % len(w)) for i in range(count)))
    exact = []
    with decimal.localcontext() as context:
        context.prec = 90
        convert = decimal.Decimal.from_float
        for row, col in positions:
            products = (convert(a) * convert(b) for a, b in zip(x[row].tolist(), w[col].tolist()))
            exact.append(float(sum(products, convert(bias[col].item()))))
    rows, cols = zip(*positions)
    return (list(rows), list(cols)), torch.tensor(exact, dtype=torch.float64)


@torch.inference_mode()
def benchmark(args, device, dtype):
    n, k = args.n, args.k
    rng = torch.Generator().manual_seed(args.seed)
    w = torch.randn(n, k, dtype=dtype, generator=rng)
    bias = torch.randn(n, dtype=dtype, generator=rng)
    inputs = torch.randn(max(args.rows), k, dtype=dtype, generator=rng)
    packed, escapes, base = pack_native_weight(w, device)
    dense, b = w.to(device), bias.to(device)
    cls = {"cpu": cpu.NfxCpuLinear, "cuda": cuda.NfxCudaLinear, "hip": hip.NfxHipLinear}[args.backend]
    make_layer = partial(cls, packed, escapes, base, k, n, dtype, b)
    layer = make_layer()
    fused = make_layer(fast=False) if args.variants and args.backend != "cpu" else None
    dd = make_layer(fp64_mode="dd") if args.variants and args.backend == "hip" and dtype == torch.float64 else None
    native = None
    compensated = None
    if args.variants and args.backend != "cpu":
        if dtype == torch.float64:
            native = make_layer(fp64_mode="native")
        else:
            native = make_layer(fp32_mode="native")
            compensated = make_layer(fp32_mode="compensated")
    print(f"\n### NF{28 if dtype == torch.float32 else 57} ({len(escapes)} escape groups)\n")
    print("| M | K | N | Path | TFLOPS | Logical bytes/forward | µs/forward | Logical GB/s | Speedup |"
          " Max abs vs CPU FP64 | Relative L2 vs CPU FP64 |")
    print("|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    decimal_rows = []
    for m in args.rows:
        xc = inputs[:m]
        x = xc.to(device)
        reference = F.linear(xc.double(), w.double(), bias.double())
        packed_bytes = packed.nbytes + escapes.nbytes
        if args.backend != "cpu" and dtype == torch.float32:
            layer = make_layer()
            layer(x)  # Select the default layout for this workload before timing.
        default_bytes = sum(t.nbytes for name, t in layer.named_buffers(recurse=False) if name != "bias")
        paths = [("dense", partial(F.linear, x, dense, b), dense.nbytes), ("default", partial(layer, x), default_bytes)]
        if args.variants:
            if compensated is not None:
                buffers = compensated.named_buffers(recurse=False)
                weight_bytes = sum(tensor.nbytes for key, tensor in buffers if key != "bias")
                paths.append(("compensated", partial(compensated, x), weight_bytes))
            if fused is not None:
                paths.append(("fused", partial(fused, x), packed_bytes))

            def decode_linear(x=x):
                return F.linear(x, layer.decode(), b)

            paths.append(("decode + GEMM", decode_linear, default_bytes))
            if dd is not None:
                paths.append(("double-double", partial(dd, x), packed_bytes))
            if native is not None:
                paths.append((f"native FP{64 if dtype == torch.float64 else 32}", partial(native, x), packed_bytes))
        if args.decimal_samples:
            indices, exact = sampled_reference(xc, w, bias, args.decimal_samples)
            decimal_rows.append((m, "CPU FP64", len(exact), ((reference[indices] - exact).norm() / exact.norm()).item()))
        cpu_times = interleaved_cpu_times(paths, args.warmup, args.samples, args.iters) if args.interleave else None
        for index, (name, fn, weight_bytes) in enumerate(paths):
            result = fn().cpu().double()
            seconds = cpu_times[index] if cpu_times else elapsed(fn, device, args.warmup, args.samples, args.iters)
            if name == "dense":
                dense_time = seconds
            traffic = weight_bytes + x.nbytes + b.nbytes + m * n * x.element_size()
            error = result - reference
            print(f"| {m} | {k} | {n} | {name} | {2 * m * k * n / seconds / 1e12:.4f} |"
                  f" {traffic} | {seconds * 1e6:.3f} | {traffic / seconds / 1e9:.1f} | {dense_time / seconds:.3f}× |"
                  f" {error.abs().max().item():.2e} | {error.norm().item() / reference.norm().item():.2e} |", flush=True)
            if args.decimal_samples:
                decimal_rows.append((m, name, len(exact), ((result[indices] - exact).norm() / exact.norm()).item()))
    if decimal_rows:
        print("\n| M | Path | Sample size | Relative L2 vs 90-digit reference |\n|---:|---|---:|---:|")
        for m, name, count, error in decimal_rows:
            print(f"| {m} | {name} | {count} | {error:.2e} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("backend", choices=("cpu", "cuda", "hip"))
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8, help="PyTorch intra-op threads")
    parser.add_argument("--cpu-list", nargs="+", type=int, help="Linux logical CPU IDs for process affinity")
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 64, 256])
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--format", choices=("nf28", "nf57", "both"), default="both")
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--iters", type=int, help="calls per sample (CPU 3, GPU 8)")
    parser.add_argument("--seed", type=int, default=7639)
    parser.add_argument("--interleave", action="store_true", help="rotate measured paths between CPU samples")
    parser.add_argument("--variants", action="store_true", help="compare all compatible inference modes")
    parser.add_argument("--decimal-samples", type=int, default=0, help="check selected dot products at 90 digits")
    args = parser.parse_args()
    if args.interleave and args.backend != "cpu":
        parser.error("--interleave requires the CPU backend")
    if args.iters is None:
        args.iters = 3 if args.backend == "cpu" else 8
    if min(args.k, args.n, *args.rows, args.samples, args.iters, args.threads) < 1 or args.k % 8:
        parser.error("dimensions, threads, samples and iterations must be positive, and K must be divisible by eight")
    if min(args.warmup, args.decimal_samples, args.device_index) < 0:
        parser.error("warmup, decimal sample count and GPU index must be nonnegative")
    if args.cpu_list:
        if not hasattr(os, "sched_getaffinity") or not set(args.cpu_list) <= os.sched_getaffinity(0):
            parser.error("select CPU IDs available to this process on Linux")
        os.sched_setaffinity(0, args.cpu_list)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cpu")
    if args.backend != "cpu":
        if (args.backend == "hip") != (torch.version.hip is not None) or not torch.cuda.is_available():
            parser.error(f"{args.backend} needs the matching PyTorch build and a visible GPU")
        device = torch.device("cuda", args.device_index)
        torch.cuda.set_device(device)
    name = "CPU" if device.type == "cpu" else torch.cuda.get_device_name(device)
    print(f"{name}, {device}, PyTorch {torch.__version__}, {args.threads} CPU threads, seed {args.seed}")
    for fmt, dtype in (("nf28", torch.float32), ("nf57", torch.float64)):
        if args.format in (fmt, "both"):
            benchmark(args, device, dtype)


if __name__ == "__main__":
    main()
