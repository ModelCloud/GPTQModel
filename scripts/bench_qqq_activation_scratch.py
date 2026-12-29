#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure QQQ portable activation quantization peak scratch and latency.

Run the same command on the baseline and candidate checkouts to reproduce the
before/after table in ``docs/kernel-scratch-lifecycle.md``.  On CUDA the peak
is ``torch.cuda.max_memory_allocated`` above the caller's input; on CPU it is
the peak live storage reported by ``TorchDispatchMode``.
"""

from __future__ import annotations

import argparse
import gc
import statistics
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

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


def _measure(args):
    device = torch.device(args.device)
    dtype = _DTYPES[args.dtype]
    x = torch.randn(args.rows, args.width, dtype=dtype, device=device)
    with torch.inference_mode():
        for _ in range(2):
            codes, scale = qqq_activation_quantize(x)
            del codes, scale
        if device.type == "cuda":
            torch.cuda.synchronize()
        gc.collect()

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated(device)
            codes, scale = qqq_activation_quantize(x)
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated(device) - baseline
            del codes, scale
        else:
            probe = _LiveBytesProbe(ignore=(x,))
            with probe:
                codes, scale = qqq_activation_quantize(x)
            peak = probe.peak
            del codes, scale

        samples_ms = []
        for _ in range(args.iters):
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            codes, scale = qqq_activation_quantize(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            samples_ms.append((time.perf_counter() - started) * 1000.0)
            del codes, scale
    return peak, samples_ms


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--dtype", choices=tuple(_DTYPES), default="bf16")
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--threads", type=int, default=8)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    torch.set_num_threads(args.threads)
    peak_bytes, samples = _measure(args)
    print(
        f"device={args.device} dtype={args.dtype} shape={args.rows}x{args.width} "
        f"peak={peak_bytes / MIB:.2f} MiB "
        f"median={statistics.median(samples):.3f} ms "
        f"min={min(samples):.3f} ms max={max(samples):.3f} ms"
    )
