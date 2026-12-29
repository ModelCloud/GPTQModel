#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure MDBF forward transient memory and latency.

Usage:
    CUDA_VISIBLE_DEVICES=4 /root/venv/bin/python scripts/bench_mdbf_scratch.py \
        --backends torch,triton --dtypes float16 --rows 1,16,512,2048

The same script runs on the pre-change tree and on the changed tree so the
before/after tables use one command, one synthetic state, and one GPU.
"""

from __future__ import annotations

import argparse
import statistics

import torch

from gptqmodel.nn_modules.qlinear.mdbf import MDBFLinear
from gptqmodel.nn_modules.qlinear.mdbf_native import MDBFNativeLinear
from gptqmodel.nn_modules.qlinear.mdbf_triton import MDBFTritonLinear


_BACKENDS = {
    "torch": MDBFLinear,
    "triton": MDBFTritonLinear,
    "native": MDBFNativeLinear,
}
_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _module(cls, dim, *, target_bits, envelope_rank, paths):
    module = cls(
        1,
        dim,
        dim,
        bias=True,
        target_bits=target_bits,
        envelope_rank=envelope_rank,
        paths=paths,
        admm_steps=0,
        register_buffers=True,
    )
    generator = torch.Generator().manual_seed(0)
    state = {}
    for name, tensor in module.named_buffers():
        if tensor is None:
            continue
        if "signs" in name:
            value = torch.randint(0, 256, tensor.shape, generator=generator, dtype=torch.uint8)
        elif name == "bias":
            value = torch.randn(tensor.shape, generator=generator) * 0.1
        else:
            value = (torch.randn(tensor.shape, generator=generator) * 0.1).half()
        state[name] = value
    module.load_state_dict(state)
    return module.cuda().eval()


def _measure(fn, repeats):
    with torch.inference_mode():
        for _ in range(2):
            fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with torch.inference_mode():
        fn()
    torch.cuda.synchronize()
    peak_mib = (torch.cuda.max_memory_allocated() - baseline) / 2**20

    samples = []
    with torch.inference_mode():
        for _ in range(repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end))
    return peak_mib, statistics.median(samples)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backends", default="torch,triton")
    parser.add_argument("--dtypes", default="float16")
    parser.add_argument("--rows", default="1,16,512,2048")
    parser.add_argument("--dim", type=int, default=4096)
    parser.add_argument("--target-bits", type=float, default=1.5)
    parser.add_argument("--envelope-rank", type=int, default=2)
    parser.add_argument("--paths", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        parser.error("this benchmark requires a CUDA or ROCm GPU")

    print(f"device={torch.cuda.get_device_name()} torch={torch.__version__}")
    print(f"{'backend':8} {'dtype':8} {'M':6} {'peak_MiB':10} {'median_ms':10}")
    rows = [int(value) for value in args.rows.split(",")]
    for backend in args.backends.split(","):
        cls = _BACKENDS[backend]
        for dtype_name in args.dtypes.split(","):
            # One module per activation dtype: the forward dtype contract locks
            # a kernel module to the first dtype it receives.
            module = _module(
                cls,
                args.dim,
                target_bits=args.target_bits,
                envelope_rank=args.envelope_rank,
                paths=args.paths,
            )
            dtype = _DTYPES[dtype_name]
            for tokens in rows:
                inputs = torch.randn(tokens, args.dim, dtype=dtype, device="cuda")
                peak, median = _measure(lambda: module(inputs), args.repeats)
                print(f"{backend:8} {dtype_name:8} {tokens:6} {peak:10.2f} {median:10.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
