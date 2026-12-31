#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure Paro rotation fallback peak memory and latency.

The unfused Paro rotation falls back to the Python rotation when the fused
CUDA kernel does not cover the shape (for example group_size != 128 or krot
not in {1, 8}).  Run this script on the baseline and candidate trees with the
same arguments to compare peak live tensor memory, latency and output bits.

    PYTHONPATH=. /root/venv/bin/python \\
        scripts/bench_paro_rotation_fallback_scratch.py \\
        --device cpu --rows 2048 --hidden 4096 --group-size 64 --krot 4
"""

from __future__ import annotations

import argparse
import hashlib
import statistics
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.utils.paro import apply_paro_rotation


MIB = 1024 * 1024
_DTYPES = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


class _LiveBytesProbe(TorchDispatchMode):
    """Track the peak live storage bytes produced during one call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        dead = [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]
        for ptr in dead:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, self.live_bytes())

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _digest(tensor: torch.Tensor) -> str:
    digest = hashlib.sha256()
    digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()[:12]


def _pairs_and_theta(hidden: int, krot: int, group_size: int, device):
    generator = torch.Generator(device="cpu").manual_seed(11)
    pairs = torch.stack(
        [
            torch.cat(
                [torch.randperm(group_size, generator=generator).to(torch.int16) for _ in range(hidden // group_size)]
            )
            for _ in range(krot)
        ]
    ).to(device=device)
    theta = (torch.randn(krot, hidden // 2, generator=generator) * 0.5).to(device=device)
    return pairs, theta


def _measure_cpu(fn, *, iters: int, warmup: int, inputs):
    for _ in range(warmup):
        out = fn()
        del out

    with _LiveBytesProbe(ignore=inputs) as probe:
        out = fn()
    peak = probe.peak
    digest = _digest(out)
    del out

    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        out = fn()
        samples.append((time.perf_counter() - start) * 1000.0)
        del out
    return peak, statistics.median(samples), digest


def _measure_cuda(fn, *, iters: int, warmup: int):
    for _ in range(warmup):
        out = fn()
        del out
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    digest = _digest(out)
    del out
    torch.cuda.synchronize()

    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        out = fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
        del out
    torch.cuda.synchronize()
    return peak, statistics.median(samples), digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=tuple(_DTYPES), default="fp16")
    parser.add_argument("--rows", default="2048")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--krot", type=int, default=4)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dtype = _DTYPES[args.dtype]
    pairs, theta = _pairs_and_theta(args.hidden, args.krot, args.group_size, device)
    scales = (torch.rand(args.hidden, generator=torch.Generator().manual_seed(17)) * 0.5 + 0.75).to(
        device=device, dtype=dtype
    )

    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(
        f"device={device_name} torch={torch.__version__} dtype={args.dtype} "
        f"hidden={args.hidden} group_size={args.group_size} krot={args.krot}"
    )
    print("rows,peak_mib,scratch_mib,median_ms,digest")
    for rows in (int(item) for item in args.rows.split(",")):
        generator = torch.Generator().manual_seed(29)
        x = torch.randn(rows, args.hidden, generator=generator).to(device=device, dtype=dtype)

        def _rotate(x=x):
            return apply_paro_rotation(
                x,
                pairs,
                theta,
                scales=scales,
                group_size=args.group_size,
            )

        if device.type == "cuda":
            peak, median_ms, digest = _measure_cuda(_rotate, iters=args.iters, warmup=args.warmup)
        else:
            peak, median_ms, digest = _measure_cpu(
                _rotate,
                iters=args.iters,
                warmup=args.warmup,
                inputs=(x, pairs, theta, scales),
            )
        output_bytes = rows * args.hidden * x.element_size()
        scratch = max(0, peak - output_bytes)
        print(f"{rows},{peak / MIB:.3f},{scratch / MIB:.3f},{median_ms:.4f},{digest}")
        del x


if __name__ == "__main__":
    main()
