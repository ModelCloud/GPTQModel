#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure AWQ search/quantization scratch peaks and latency.

Run the same command on the base and candidate checkouts.  Peak memory is the
synchronized ``torch.cuda.max_memory_allocated`` delta on CUDA and the peak
live bytes of newly allocated storages from a ``TorchDispatchMode`` probe on
CPU.  Inputs are excluded from both probes.  Latency is the median wall-clock
time per call.

Usage:
    PYTHONPATH=. /root/venv/bin/python scripts/bench_awq_search_memory.py --device cpu --columns 1024 --capture-rows 16384 --weight-rows 16384 --replay-rows 4096
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python scripts/bench_awq_search_memory.py --device cuda:0
"""

from __future__ import annotations

import argparse
import os
import statistics
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel_torch.awq_search import activation_mean, replay_mse, weight_mean


class _AllocationProbe(TorchDispatchMode):
    """Track the peak live bytes of storages allocated after the inputs."""

    def __init__(self, inputs=()):
        super().__init__()
        self._existing = {
            tensor.untyped_storage().data_ptr()
            for tensor in inputs
            if isinstance(tensor, torch.Tensor)
        }
        self._live = {}
        self.peak_bytes = 0

    def _live_bytes(self):
        total = 0
        dead = []
        for ptr, (ref, nbytes) in self._live.items():
            if ref() is None:
                dead.append(ptr)
            else:
                total += nbytes
        for ptr in dead:
            del self._live[ptr]
        return total

    def _record(self, value):
        if not isinstance(value, torch.Tensor):
            return
        storage = value.untyped_storage()
        ptr = storage.data_ptr()
        if ptr == 0 or ptr in self._existing or ptr in self._live:
            return
        self._live[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak_bytes = max(self.peak_bytes, self._live_bytes())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        values = out if isinstance(out, tuple) else (out,)
        for value in values:
            self._record(value)
        self.peak_bytes = max(self.peak_bytes, self._live_bytes())
        return out


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _peak_bytes(device, inputs, fn):
    _sync(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        result = fn()
        _sync(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline
        del result
        return peak
    with _AllocationProbe(inputs) as probe:
        result = fn()
    del result
    return probe.peak_bytes


def _median_ms(device, fn, warmup, iters):
    for _ in range(warmup):
        fn()
    _sync(device)
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        _sync(device)
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def _benchmark_cases(device, args):
    columns = args.columns
    capture_rows = args.capture_rows
    weight_rows = args.weight_rows
    replay_rows = args.replay_rows
    generator = torch.Generator(device=device).manual_seed(20261230)

    capture_fp16 = torch.randn(
        capture_rows,
        columns,
        dtype=torch.float16,
        device=device,
        generator=generator,
    )
    yield (
        "activation_mean fp16",
        (capture_fp16,),
        lambda capture=capture_fp16: activation_mean(capture, capture_rows),
    )
    del capture_fp16
    if device.type == "cuda":
        torch.cuda.empty_cache()

    capture_fp32 = torch.randn(
        capture_rows,
        columns,
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    yield (
        "activation_mean fp32",
        (capture_fp32,),
        lambda capture=capture_fp32: activation_mean(capture, capture_rows),
    )
    del capture_fp32
    if device.type == "cuda":
        torch.cuda.empty_cache()

    weight_fp32 = torch.randn(
        weight_rows,
        columns,
        dtype=torch.float32,
        device=device,
        generator=generator,
    )
    yield (
        "weight_mean fp32",
        (weight_fp32,),
        lambda weight=weight_fp32: weight_mean([weight], 128),
    )
    del weight_fp32
    if device.type == "cuda":
        torch.cuda.empty_cache()

    weight_fp16 = torch.randn(
        weight_rows,
        columns,
        dtype=torch.float16,
        device=device,
        generator=generator,
    )
    yield (
        "weight_mean fp16",
        (weight_fp16,),
        lambda weight=weight_fp16: weight_mean([weight], 128),
    )
    del weight_fp16
    if device.type == "cuda":
        torch.cuda.empty_cache()

    for dtype, label in (
        (torch.float16, "fp16"),
        (torch.bfloat16, "bf16"),
        (torch.float32, "fp32"),
    ):
        reference = torch.randn(
            replay_rows,
            columns,
            dtype=dtype,
            device=device,
            generator=generator,
        )
        output = torch.randn(
            replay_rows,
            columns,
            dtype=dtype,
            device=device,
            generator=generator,
        )
        yield (
            f"replay_mse {label}",
            (reference, output),
            lambda ref=reference, out=output: replay_mse(
                [(ref, out)], device=device, denominator_floor=1
            ),
        )
        del reference, output
        if device.type == "cuda":
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--columns", type=int, default=4096)
    parser.add_argument("--capture-rows", type=int, default=32768)
    parser.add_argument("--weight-rows", type=int, default=16384)
    parser.add_argument("--replay-rows", type=int, default=43690)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if device.type == "cuda" and args.device == "cuda":
        args.device = "cuda:0"
        device = torch.device(args.device)
    if device.type == "cpu":
        # Keep the default CPU run bounded while still exceeding every tile.
        if args.replay_rows > 4096:
            args.replay_rows = 4096
        if args.columns > 1024:
            args.columns = 1024
    if device.type == "cpu" and args.capture_rows > 32768:
        args.capture_rows = 32768

    torch.manual_seed(20261230)
    load = os.getloadavg() if hasattr(os, "getloadavg") else ()
    print(
        f"# device={device} columns={args.columns} capture_rows={args.capture_rows} "
        f"weight_rows={args.weight_rows} replay_rows={args.replay_rows} "
        f"torch={torch.__version__} "
        f"accelerator={torch.cuda.get_device_name(device) if device.type == 'cuda' else 'n/a'} "
        f"threads={torch.get_num_threads()} loadavg={load}"
    )
    print(f"{'operation':28s} {'peak MiB':>10s} {'latency ms':>12s}")

    for name, inputs, fn in _benchmark_cases(device, args):
        peak = _peak_bytes(device, inputs, fn)
        latency = _median_ms(device, fn, args.warmup, args.iters)
        print(f"{name:28s} {peak / (1024 * 1024):10.2f} {latency:12.3f}")
        del inputs, fn


if __name__ == "__main__":
    main()
