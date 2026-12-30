#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure QQQ activation-quantization peak scratch and latency.

Run this script on the baseline and candidate checkouts to reproduce the
before/after table in ``docs/kernel-scratch-lifecycle.md``.  CUDA peaks are
``torch.cuda.max_memory_allocated`` deltas around one call above the caller's
input; CPU peaks are the live-storage maximum tracked by ``TorchDispatchMode``.
Latency is the median of repeated calls after warmup.
"""

from __future__ import annotations

import argparse
import gc
import statistics
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.qqq_cuda import dynamic_quant
from gptqmodel.quantization.qqq_activation import qqq_activation_quantize


MIB = 1024 * 1024
_DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live bytes of tensors produced by Torch ops during one call."""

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
        for ptr in [p for p, (ref, _) in self._refs.items() if ref() is None]:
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

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        self.peak = max(self.peak, self.live_bytes())
        return result


def _time_cuda(fn, iters):
    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        torch.cuda.synchronize()
        start.record()
        out = fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
        del out
    return samples


def _time_host(fn, iters):
    samples = []
    for _ in range(iters):
        started = time.perf_counter()
        out = fn()
        samples.append((time.perf_counter() - started) * 1000.0)
        del out
    return samples


def _measure(fn, x, *, device, iters):
    def call():
        return fn(x)

    with torch.inference_mode():
        for _ in range(5):
            out = call()
            del out
        if device == "cuda":
            torch.cuda.synchronize()
        gc.collect()

        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            out = call()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() - baseline
            del out
            samples = _time_cuda(call, iters)
        else:
            probe = _LiveBytesProbe(ignore=(x,))
            with probe:
                out = call()
            peak = probe.peak
            del out
            samples = _time_host(call, iters)
    return peak, samples


def _tensor_storage(rows, width, dtype, device, *, kind):
    if kind == "contiguous":
        x = torch.randn(rows, width, dtype=dtype, device=device)
    elif kind == "padded_rows":
        storage = torch.randn(rows, width + 4, dtype=dtype, device=device)
        x = storage[:, :width]
    elif kind == "column_stride":
        storage = torch.randn(rows, width * 2, dtype=dtype, device=device)
        x = storage[:, ::2]
    elif kind == "noncontiguous_3d":
        base = torch.randn(rows // 2, 2, width, dtype=dtype, device=device)
        x = base.permute(1, 0, 2)
    else:
        raise ValueError(kind)
    return x


def _scenarios(dtype):
    return [
        # (name, fn, shape, kind, rows, width)
        ("native decode M=1", dynamic_quant, "1x4096", "contiguous", 1, 4096),
        ("native decode M=16", dynamic_quant, "16x4096", "contiguous", 16, 4096),
        ("native prefill M=512", dynamic_quant, "512x4096", "contiguous", 512, 4096),
        ("native prefill M=2048", dynamic_quant, "2048x4096", "contiguous", 2048, 4096),
        ("native padded rows", dynamic_quant, "2048x4096", "padded_rows", 2048, 4096),
        ("native column stride", dynamic_quant, "2048x4096", "column_stride", 2048, 4096),
        ("portable direct 4M", qqq_activation_quantize, "1024x4096", "contiguous", 1024, 4096),
        ("portable 2D prefill", qqq_activation_quantize, "4096x4096", "contiguous", 4096, 4096),
        ("portable 3D strided", qqq_activation_quantize, "2x2048x4096", "noncontiguous_3d", 4096, 4096),
    ]


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=tuple(_DTYPES), default="bf16")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--scenario", default=None, help="Only run scenario names containing this substring")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; pass --device cpu")
    dtype = _DTYPES[args.dtype]
    device = torch.device(args.device)
    for name, fn, shape, kind, rows, width in _scenarios(dtype):
        if args.scenario and args.scenario not in name:
            continue
        # Only the portable quantizer is meaningful on CPU in this sweep.
        if args.device == "cpu" and fn is dynamic_quant:
            continue
        x = _tensor_storage(rows, width, dtype, device, kind=kind)
        peak, samples = _measure(fn, x, device=args.device, iters=args.iters)
        print(
            f"{name:24s} shape={shape:12s} layout={kind:15s} "
            f"peak={peak / MIB:7.2f} MiB "
            f"median={statistics.median(samples):7.3f} ms "
            f"min={min(samples):7.3f} max={max(samples):7.3f}"
        )
        del x
