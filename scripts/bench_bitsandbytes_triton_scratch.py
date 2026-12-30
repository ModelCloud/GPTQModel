# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure BitsAndBytes Triton 4-bit GEMM peak scratch and latency.

The fused GEMM should read compressed ``uint8`` block scales directly and
accept strided operands without materializing an expanded FP32 scale vector or
contiguous copies.  This script measures the delta of
``torch.cuda.max_memory_allocated`` around one call (after warmup and
``empty_cache``) and the median CUDA-event latency for decode and prefill row
counts.

Run against the current checkout:

    PYTHONPATH=. python scripts/bench_bitsandbytes_triton_scratch.py \
        --in-features 4096 --out-features 11008 --rows 1,16,2048

To compare against a baseline worktree, point ``--repo`` at that checkout:

    python scripts/bench_bitsandbytes_triton_scratch.py \
        --repo /path/to/base --in-features 4096 --out-features 11008 --rows 1,16,2048
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        default=str(Path(__file__).resolve().parents[1]),
        help="checkout whose gptqmodel package is imported",
    )
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=11008)
    parser.add_argument("--rows", default="1,16,512,2048", help="comma-separated row counts")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--compress", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strided", action="store_true", help="pass a stride-2 activation view")
    parser.add_argument(
        "--strided-packed",
        action="store_true",
        help="pass a stride-2 packed weight view",
    )
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _peak_delta(fn) -> int:
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline


def _median_ms(fn, iters: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def main() -> int:
    args = _parse_args()
    sys.path.insert(0, str(Path(args.repo).resolve()))
    import bitsandbytes as bnb

    from gptqmodel.nn_modules.qlinear import bitsandbytes_triton as bt

    dtype = getattr(torch, args.dtype)
    rows_list = [int(value) for value in args.rows.split(",") if value]
    torch.manual_seed(args.seed)
    weight = torch.randn(
        args.out_features, args.in_features, device="cuda", dtype=dtype
    )
    packed, state = bnb.functional.quantize_4bit(
        weight,
        blocksize=64,
        compress_statistics=args.compress,
        quant_type="nf4",
        quant_storage=torch.uint8,
    )
    del weight
    if args.strided_packed:
        flat = packed.reshape(-1)
        storage = torch.empty(flat.numel() * 2, device=flat.device, dtype=flat.dtype)
        packed = storage[::2]
        packed.copy_(flat)
        assert not packed.is_contiguous()
    bias = torch.randn(args.out_features, device="cuda", dtype=dtype)
    device_name = torch.cuda.get_device_name(0)
    results = []
    for rows in rows_list:
        if args.strided:
            storage = torch.randn(
                rows, args.in_features * 2, device="cuda", dtype=dtype
            )
            x = storage[:, ::2]
        else:
            x = torch.randn(rows, args.in_features, device="cuda", dtype=dtype)
        def forward():
            return bt.matmul_4bit(
                x, packed, state, bias=bias, out_dtype=dtype
            )
        peak_bytes = _peak_delta(forward)
        median_ms = _median_ms(forward, args.iters, args.warmup)
        output_bytes = rows * args.out_features * x.element_size()
        results.append({
            "rows": rows,
            "peak_bytes": peak_bytes,
            "output_bytes": output_bytes,
            "median_ms": round(median_ms, 5),
        })
    print(json.dumps({
        "device": device_name,
        "repo": str(Path(args.repo).resolve()),
        "in_features": args.in_features,
        "out_features": args.out_features,
        "dtype": args.dtype,
        "compressed": args.compress,
        "strided": args.strided,
        "strided_packed": args.strided_packed,
        "results": results,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
