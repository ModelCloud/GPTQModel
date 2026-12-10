# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure biased dense and default NFX projection memory in isolated Linux workers.

PYTHONPATH=. python scripts/bench_nfx_memory.py cuda --rows 1 512 --n 4096 --k 4096 --json

One fresh process runs each (format, M, path). Construction starts with the
input resident and includes generating a CPU source weight, bias and building
the layer. First forward includes lazy layout conversion and JIT loading.
Steady forward follows additional warmup calls. Peaks include the output.
End readings follow output release and device synchronization. The CPU RSS
includes the interpreter, shared libraries and retained allocator arenas.
GPU figures cover the PyTorch allocator, excluding driver context and external
allocations. Reserved GPU memory includes free blocks held by the allocator.
Neither cache is purged between phases. JSON prints one record per worker in bytes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def cpu_memory():
    values = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        name, _, rest = line.partition(":")
        if name in ("VmRSS", "VmHWM"):
            values[name] = int(rest.split()[0]) * 1024
    return values


def run_worker(args):
    import torch
    from torch.nn import functional as F

    from gptqmodel_nfx import cpu, cuda, hip

    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    gpu = args.backend != "cpu"
    if gpu:
        if not torch.cuda.is_available() or (args.backend == "hip") != bool(torch.version.hip):
            raise RuntimeError(f"{args.backend} requires the matching PyTorch build and an available GPU")
        torch.cuda.set_device(args.device_index)
    device = torch.device("cuda", args.device_index) if gpu else torch.device("cpu")
    dtype = torch.float32 if args.format == "nf28" else torch.float64
    m, = args.rows
    x = torch.randn(m, args.k, generator=torch.Generator().manual_seed(args.seed + 1), dtype=dtype).to(device)
    buffers = []
    layer = None

    def build():
        nonlocal layer, buffers
        generator = torch.Generator().manual_seed(args.seed)
        weight = torch.randn(args.n, args.k, generator=generator, dtype=dtype)
        bias = torch.randn(args.n, generator=generator, dtype=dtype)
        if args.path == "dense":
            buffers = [weight.to(device), bias.to(device)]
        elif args.backend == "cpu":
            layer = cpu.NfxCpuLinear.from_weight(weight, bias)
        else:
            cls = hip.NfxHipLinear if args.backend == "hip" else cuda.NfxCudaLinear
            layer = cls.from_weight(weight, bias, device=device)

    def forward():
        output = F.linear(x, *buffers) if layer is None else layer(x)
        if output.shape != (m, args.n) or output.dtype != dtype:
            raise RuntimeError("incorrect projection output")
        if gpu:
            torch.cuda.synchronize(device)

    def snapshot():
        if gpu:
            stats = torch.cuda.memory_stats(device)
            return {
                metric: (stats[f"{metric}_bytes.all.current"], stats[f"{metric}_bytes.all.peak"])
                for metric in ("allocated", "reserved")
            }
        stats = cpu_memory()
        return {"rss": (stats["VmRSS"], stats["VmHWM"])}

    def measure(action):
        if gpu:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        else:
            # Reset this worker's RSS high-water mark to its current RSS (Linux >= 4.0).
            Path("/proc/self/clear_refs").write_text("5\n")
        start = snapshot()
        action()
        if gpu:
            torch.cuda.synchronize(device)
        end = snapshot()
        result = {}
        for metric, (resident, high) in end.items():
            before = start[metric][0]
            result[metric] = {
                "start": before, "peak": high, "peak_increment": high - before, "resident": resident,
            }
        result["layer_bytes"] = sum(t.nbytes for t in (buffers if layer is None else layer.buffers()))
        return result

    with torch.inference_mode():
        construction = measure(build)
        first = measure(forward)
        for _ in range(args.warmup):
            forward()
        steady = measure(forward)
    return {
        "backend": args.backend, "device_index": args.device_index if gpu else None, "torch": str(torch.__version__),
        "device_name": torch.cuda.get_device_name(device) if gpu else "CPU",
        "seed": args.seed, "threads": args.threads, "warmup": args.warmup,
        "format": args.format, "m": m, "k": args.k, "n": args.n, "path": args.path,
        "construction": construction, "first": first, "steady": steady,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("backend", choices=("cpu", "cuda", "hip"))
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 512])
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--format", choices=("nf28", "nf57", "both"), default="both")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7639)
    parser.add_argument("--json", action="store_true", help="emit JSON lines in bytes")
    parser.add_argument("--path", choices=("dense", "default"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(*args.rows, args.n, args.k, args.threads) < 1 or args.k % 8 or args.warmup < 0:
        parser.error("M, N, K and threads must be positive, K divisible by 8 and warmup nonnegative")
    if args.path:
        print(json.dumps(run_worker(args)))
        return
    if not args.json:
        print("| Format | M | K | N | Path | Phase | Metric | Start MiB | Peak MiB | Peak Δ MiB |"
              " End MiB | Layer+bias MiB |\n|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|---:|")
    for fmt in (("nf28", "nf57") if args.format == "both" else (args.format,)):
        for m in args.rows:
            for path in ("dense", "default"):
                cmd = [sys.executable, str(Path(__file__).resolve()), args.backend, "--rows", str(m),
                       "--n", str(args.n), "--k", str(args.k), "--threads", str(args.threads), "--format", fmt,
                       "--device-index", str(args.device_index), "--warmup", str(args.warmup),
                       "--seed", str(args.seed), "--path", path]
                child = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
                if child.returncode:
                    sys.stderr.write(child.stdout)
                    raise SystemExit(f"{fmt} M={m} {path} worker exited with status {child.returncode}")
                record = json.loads(child.stdout.strip().splitlines()[-1])
                if args.json:
                    print(json.dumps(record), flush=True)
                    continue
                for phase in ("construction", "first", "steady"):
                    stats = record[phase]
                    for metric in ("rss", "allocated", "reserved"):
                        if metric in stats:
                            vals = [stats[metric][key] for key in ("start", "peak", "peak_increment", "resident")]
                            cells = " | ".join(f"{val / 2**20:.2f}" for val in [*vals, stats["layer_bytes"]])
                            print(f"| {fmt} | {m} | {args.k} | {args.n} | {path} | {phase} | {metric} | {cells} |",
                                  flush=True)


if __name__ == "__main__":
    main()
