# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure BitsAndBytes CUDA 4-bit decode peak scratch and latency.

The native decode kernel should read compressed block scales directly and
accept a uniformly strided packed byte view instead of materializing an FP32
scale vector or contiguous packed copy beside the requested output.  This
script measures the delta of ``torch.cuda.max_memory_allocated`` around one
``dequantize_4bit`` call (after warmup and ``empty_cache``) and the median
CUDA-event latency.

Run against the current checkout:

    PYTHONPATH=. python scripts/bench_bitsandbytes_cuda_scratch.py \
        --in-features 4096 --out-features 11008 --dtype float16

To compare against a baseline worktree, point ``--repo`` at that checkout.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import torch


_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        default=str(Path(__file__).resolve().parents[1]),
        help="checkout whose gptqmodel package is imported",
    )
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=11008)
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default="float16")
    parser.add_argument("--blocksize", type=int, default=64)
    parser.add_argument(
        "--compress", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--strided-packed",
        action="store_true",
        help="pass a stride-2 uint8 view of the packed weight",
    )
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _peak_delta(fn):
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline, result


def _median_ms(fn, iters: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        result = fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
        del result
    return statistics.median(samples)


def main() -> int:
    args = _parse_args()
    sys.path.insert(0, str(Path(args.repo).resolve()))
    import bitsandbytes as bnb

    from gptqmodel.nn_modules.qlinear import bitsandbytes_cuda as bc

    dtype = _DTYPES[args.dtype]
    torch.manual_seed(args.seed)
    weight = torch.randn(
        args.out_features, args.in_features, device="cuda", dtype=dtype
    )
    packed, state = bnb.functional.quantize_4bit(
        weight,
        blocksize=args.blocksize,
        compress_statistics=args.compress,
        quant_type="nf4",
        quant_storage=torch.uint8,
    )
    del weight
    if args.strided_packed:
        flat = packed.reshape(-1)
        storage = torch.empty(flat.numel() * 2, device=flat.device, dtype=flat.dtype)
        view = storage[::2]
        view.copy_(flat)
        assert not view.is_contiguous()
        packed = view

    def decode():
        return bc.dequantize_4bit(packed, state, dtype)

    output_bytes = args.out_features * args.in_features * torch.empty(
        (), dtype=dtype
    ).element_size()
    peak_bytes, result = _peak_delta(decode)
    assert result.shape == (args.out_features, args.in_features)
    del result
    torch.cuda.empty_cache()
    median_ms = _median_ms(decode, args.iters, args.warmup)

    report = {
        "device": torch.cuda.get_device_name(0),
        "dtype": args.dtype,
        "in_features": args.in_features,
        "out_features": args.out_features,
        "blocksize": args.blocksize,
        "compress": args.compress,
        "strided_packed": args.strided_packed,
        "output_mib": round(output_bytes / 1024**2, 3),
        "peak_mib": round(peak_bytes / 1024**2, 3),
        "extra_mib": round((peak_bytes - output_bytes) / 1024**2, 3),
        "median_ms": round(median_ms, 4),
    }
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
