# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure BitsAndBytes INT8 forward peak scratch memory and latency.

    PYTHONPATH=. python scripts/bench_bitsandbytes_int8_memory.py \
        --in-features 4096 --out-features 4096 --rows 2048 --dtype bfloat16

The peak is the delta of ``torch.cuda.max_memory_allocated`` over the resident
packed layer and activation, measured after a warmup call and an
``empty_cache``. Latency is the median CUDA-event time (or wall clock on CPU)
over ``--iters`` calls. The script only builds and forwards a layer; it never
changes a repository file or retains a dense weight.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from gptqmodel.nn_modules.qlinear.bitsandbytes import BitsAndBytesLinear


_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def _build(kernel_dtype: torch.dtype, in_features: int, out_features: int, device: torch.device):
    torch.manual_seed(2048)
    linear = nn.Linear(in_features, out_features, bias=True).to(kernel_dtype).eval()
    kernel = BitsAndBytesLinear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        dtype=kernel_dtype,
    ).eval()
    kernel.pack_original(linear=linear, scales=None, zeros=None)
    kernel.post_init()
    return kernel.to(device)


def _latency_ms(fn, iters: int, cuda: bool) -> tuple[float, float]:
    for _ in range(5):
        fn()
    if cuda:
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
    else:
        samples = []
        for _ in range(iters):
            start = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples), min(samples)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default="bfloat16")
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--device", default="auto", help="'auto', 'cpu' or a torch device string")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    cuda = device.type == "cuda"
    dtype = _DTYPES[args.dtype]

    kernel = _build(dtype, args.in_features, args.out_features, device)
    x = torch.randn(args.rows, args.in_features, device=device, dtype=dtype)

    def forward():
        with torch.inference_mode():
            return kernel(x)

    # Warm up the allocator and the packed forward before measuring.
    for _ in range(3):
        forward()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = forward()
        torch.cuda.synchronize()
        peak_bytes = torch.cuda.max_memory_allocated() - baseline
        del out
    else:
        peak_bytes = None

    median_ms, min_ms = _latency_ms(forward, args.iters, cuda)
    retained_bytes = sum(
        tensor.numel() * tensor.element_size() for tensor in kernel.list_buffers() if tensor is not None
    )
    result = {
        "device": str(device),
        "dtype": args.dtype,
        "in_features": args.in_features,
        "out_features": args.out_features,
        "rows": args.rows,
        "peak_mib": None if peak_bytes is None else round(peak_bytes / 2**20, 1),
        "median_ms": round(median_ms, 4),
        "min_ms": round(min_ms, 4),
        "retained_mib": round(retained_bytes / 2**20, 2),
    }
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
