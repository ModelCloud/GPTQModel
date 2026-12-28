#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure GGUF Torch dequantization peak memory and latency on CUDA.

Run this script from the checkout whose ``gptqmodel`` package should be
measured, or put that checkout first on ``PYTHONPATH``. Each qtype is built in
its own process so the allocator baseline contains only the packed weight and
one measurement cannot reuse another qtype's reserved blocks.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import subprocess
import sys
import time

import torch

from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear


MIB = 1024 * 1024
_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _module(bits: str, in_features: int, out_features: int, device: torch.device) -> GGUFTorchLinear:
    torch.manual_seed(0)
    linear = torch.nn.Linear(in_features, out_features, bias=False, dtype=torch.float32).eval()
    with torch.no_grad():
        linear.weight.normal_(0.0, 0.02)
    module = GGUFTorchLinear(
        bits=bits,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=False,
    )
    module.pack_original(linear, scales=None, zeros=None)
    return module.to(device).eval()


def _measure_one(args: argparse.Namespace) -> dict:
    device = torch.device(args.device)
    dtype = _DTYPES[args.dtype]
    module = _module(args.qtype, args.in_features, args.out_features, device)

    if args.mode == "dequant":
        def fn():
            return module.dequantize_weight(device=device, dtype=dtype)
    else:
        x = torch.randn(args.rows, args.in_features, device=device, dtype=dtype)

        def fn():
            return module(x)

    for _ in range(args.warmup):
        output = fn()
        del output
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    output = fn()
    torch.cuda.synchronize()
    peak_bytes = torch.cuda.max_memory_allocated() - baseline
    del output

    samples_ms: list[float] = []
    for _ in range(args.iters):
        torch.cuda.synchronize()
        started = time.perf_counter()
        output = fn()
        torch.cuda.synchronize()
        samples_ms.append((time.perf_counter() - started) * 1000.0)
        del output
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "qtype": args.qtype,
        "mode": args.mode,
        "shape": [args.in_features, args.out_features],
        "rows": args.rows if args.mode == "forward" else None,
        "dtype": args.dtype,
        "peak_mib": peak_bytes / MIB,
        "median_ms": statistics.median(samples_ms),
        "min_ms": min(samples_ms),
        "max_ms": max(samples_ms),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--mode", choices=("dequant", "forward"), default="dequant")
    parser.add_argument("--qtype", default="q4_0")
    parser.add_argument(
        "--qtypes",
        default="q4_0,q8_0,q4_k_m,q5_k_m,q6_k",
        help="Comma-separated qtypes measured when not running as a child.",
    )
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--rows", type=int, default=64)
    parser.add_argument("--dtype", choices=tuple(_DTYPES), default="float16")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args()


def _run_all(args: argparse.Namespace) -> None:
    if args.child:
        result = _measure_one(args)
        print(json.dumps(result))
        return
    if args.device != "cuda" or not torch.cuda.is_available():
        raise SystemExit("This benchmark requires a CUDA device.")
    for qtype in args.qtypes.split(","):
        child = [
            sys.executable,
            __file__,
            "--child",
            "--device",
            args.device,
            "--mode",
            args.mode,
            "--in-features",
            str(args.in_features),
            "--out-features",
            str(args.out_features),
            "--rows",
            str(args.rows),
            "--dtype",
            args.dtype,
            "--warmup",
            str(args.warmup),
            "--iters",
            str(args.iters),
            "--json",
            "--qtype",
            qtype,
        ]
        completed = subprocess.run(
            child,
            check=True,
            text=True,
            capture_output=True,
        )
        result = json.loads(completed.stdout.strip().splitlines()[-1])
        if args.json:
            print(json.dumps(result))
        else:
            rows = f" rows={result['rows']}" if result["rows"] is not None else ""
            print(
                f"{result['qtype']:7s} {result['mode']:7s} "
                f"shape={result['shape'][0]}x{result['shape'][1]}{rows} "
                f"{result['dtype']} peak={result['peak_mib']:6.2f} MiB "
                f"median={result['median_ms']:7.3f} ms "
                f"min={result['min_ms']:7.3f} max={result['max_ms']:7.3f}"
            )


if __name__ == "__main__":
    _run_all(_parse_args())
