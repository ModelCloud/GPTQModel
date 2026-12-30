# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure native NFX CPU forward scratch and latency in fresh workers.

Each worker builds one packed layer and input, resets its peak RSS, then runs
one measured forward to capture the peak increment. Warm forwards follow to
report median latency for small-M decode and large-M prefill. The peak includes
the output tensor and call-local scratch, not just the scratch allocation.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _memory(key: str) -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        name, _, rest = line.partition(":")
        if name == key:
            return int(rest.split()[0]) * 1024
    raise RuntimeError(f"{key} is unavailable on this Linux host")


def run_worker(args) -> dict:
    sys.path.insert(0, str(ROOT))
    import torch

    from gptqmodel_nfx.cpu import NfxCpuLinear, load

    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    fmt = args.format[0]
    dtype = torch.float32 if fmt == "nf28" else torch.float64
    generator = torch.Generator().manual_seed(args.seed)
    weight = torch.randn(args.n, args.k, generator=generator, dtype=dtype)
    bias = torch.randn(args.n, generator=generator, dtype=dtype)
    layer = NfxCpuLinear.from_weight(weight, bias)
    del weight, bias
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass
    rows = args.rows[0]
    inputs = torch.randn(
        rows, args.k, generator=torch.Generator().manual_seed(args.seed + 1), dtype=dtype
    )
    module = load()
    if not module.has_vbmi():
        raise RuntimeError("native NFX prefill requires AVX-512 VBMI on this host")

    with torch.inference_mode():
        Path("/proc/self/clear_refs").write_text("5\n")
        resident = _memory("VmRSS")
        start = time.perf_counter()
        output = layer(inputs)
        elapsed = time.perf_counter() - start
        peak = _memory("VmHWM")
        if output.shape != (rows, args.n) or output.dtype != dtype:
            raise RuntimeError("unexpected native NFX output shape or dtype")
        del output
        for _ in range(args.warmup):
            output = layer(inputs)
            del output
        samples = []
        for _ in range(args.iters):
            start = time.perf_counter()
            output = layer(inputs)
            samples.append((time.perf_counter() - start) * 1e3)
            del output
    return {
        "format": fmt, "rows": rows, "k": args.k, "n": args.n,
        "threads": args.threads, "peak_increment_bytes": peak - resident,
        "first_ms": elapsed * 1e3, "median_ms": statistics.median(samples),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=("nf28", "nf57"), nargs="+", default=["nf28", "nf57"])
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 4096])
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7639)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=7)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if min(args.k, args.n, args.threads, args.iters) < 1 or args.warmup < 0 or min(args.rows) < 1 or args.k % 8:
        parser.error("N, K, threads, rows, warmup and iters must be positive; K must be divisible by 8")
    if args.worker:
        print(json.dumps(run_worker(args)), flush=True)
        return
    if not args.json:
        print("| Format | M | Peak Δ MiB | First ms | Median ms |")
        print("|---|---:|---:|---:|---:|")
    for fmt in args.format:
        for rows in args.rows:
            command = [
                sys.executable, str(Path(__file__).resolve()), "--format", fmt, "--rows", str(rows),
                "--n", str(args.n), "--k", str(args.k), "--threads", str(args.threads),
                "--seed", str(args.seed), "--warmup", str(args.warmup), "--iters", str(args.iters),
                "--worker",
            ]
            result = subprocess.run(command, capture_output=True, text=True, check=False)
            if result.returncode:
                sys.stderr.write(result.stderr)
                raise SystemExit(f"{fmt} M={rows} worker exited with status {result.returncode}")
            record = json.loads(result.stdout.strip().splitlines()[-1])
            if args.json:
                print(json.dumps(record), flush=True)
            else:
                print(
                    f"| {record['format']} | {record['rows']} | "
                    f"{record['peak_increment_bytes'] / 2**20:.2f} | "
                    f"{record['first_ms']:.2f} | {record['median_ms']:.2f} |",
                    flush=True,
                )


if __name__ == "__main__":
    main()
