#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure peak memory and latency of the native-capture handoff copy.

``ModuleLooper`` hands a completed native calibration capture to the next
GPTQ-family processor.  The baseline used ``copy.deepcopy`` on the whole
``InputCache``, duplicating every captured activation, mask and position
tensor.  The candidate keeps independent containers but aliases the read-only
tensor storage.

Run on the same tree for an in-process before/after comparison:

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_looper_capture_copy.py --device cuda \
        --seq 2048 --hidden 4096 --batches 8 --mode both

Run with ``--mode baseline`` on the base checkout and ``--mode candidate`` on
the candidate checkout for a same-command A/B.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
import gc
import statistics
import threading
import time

import torch

from gptqmodel.looper.input_cache import CapturedAttnMasks, InputCache


MIB = 1024 * 1024


def _rss_bytes():
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS missing from /proc/self/status")


class _RssPeak:
    def __init__(self):
        self.peak = 0
        self.base = 0
        self._stop = False
        self._thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self._stop:
            value = _rss_bytes()
            if value > self.peak:
                self.peak = value
            time.sleep(0.0005)

    def __enter__(self):
        gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except OSError:
            pass
        self.base = _rss_bytes()
        self.peak = self.base
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._stop = True
        self._thread.join()
        self.peak = max(self.peak, _rss_bytes())
        return False


def _unique_storage_bytes(*caches):
    seen = {}

    def visit(value):
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            seen[storage.data_ptr()] = storage.nbytes()
        elif isinstance(value, InputCache):
            for field in (
                value.layer_inputs,
                value.layer_input_kwargs,
                value.position_ids,
                value.attention_masks,
                value.src_inputs,
                value.branch_first_layer_inputs,
            ):
                visit(field)
        elif isinstance(value, CapturedAttnMasks):
            for mask, keep in value._entries:
                visit(mask)
                visit(keep)
        elif isinstance(value, dict):
            for key, item in value.items():
                visit(key)
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    for cache in caches:
        visit(cache)
    return sum(seen.values())


def _build_cache(device, dtype, batch, seq, hidden, batches):
    torch.manual_seed(2026)
    inputs = [
        torch.randn(batch, seq, hidden, dtype=dtype, device=device)
        for _ in range(batches)
    ]
    positions = [
        torch.arange(seq, device=device, dtype=torch.long)
        .unsqueeze(0)
        .expand(batch, -1)
        .clone()
        for _ in range(batches)
    ]
    masks = CapturedAttnMasks()
    kwargs = []
    for index in range(batches):
        mask = torch.zeros(
            batch, 1, seq, seq, dtype=torch.bool, device=device
        )
        keep = torch.ones(batch, seq, dtype=torch.bool, device=device)
        masks.capture(mask, keep)
        kwargs.append({"position_ids": positions[index]})
    return InputCache(
        layer_inputs=[[tensor] for tensor in inputs],
        layer_input_kwargs=kwargs,
        position_ids=positions,
        attention_masks=masks,
    )


def _clone(cache, mode):
    if mode == "baseline":
        return copy.deepcopy(cache)
    if mode == "candidate":
        return cache.copy_for_consumer()
    raise ValueError(f"unknown mode {mode!r}")


def _measure(cache, mode, rounds, warmup, device):
    def fn():
        return _clone(cache, mode)

    for _ in range(warmup):
        output = fn()
        del output
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    latencies = []
    peak_deltas = []
    source_storage = _unique_storage_bytes(cache)
    extra_storage = (
        _unique_storage_bytes(cache, _clone(cache, mode)) - source_storage
    )
    for _ in range(rounds):
        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            start = time.perf_counter()
            output = fn()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated() - baseline
            del output
            torch.cuda.empty_cache()
        else:
            with _RssPeak() as rss:
                start = time.perf_counter()
                output = fn()
                elapsed = time.perf_counter() - start
            peak = max(rss.peak - rss.base, 0)
            del output
        gc.collect()
        latencies.append(elapsed)
        peak_deltas.append(peak)

    return {
        "mode": mode,
        "latency_median_ms": statistics.median(latencies) * 1e3,
        "latency_min_ms": min(latencies) * 1e3,
        "latency_max_ms": max(latencies) * 1e3,
        "peak_delta_mib": statistics.median(peak_deltas) / MIB,
        "peak_delta_min_mib": min(peak_deltas) / MIB,
        "peak_delta_max_mib": max(peak_deltas) / MIB,
        "extra_unique_storage_mib": extra_storage / MIB,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--mode", default="both", choices=["baseline", "candidate", "both"])
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)

    cache = _build_cache(
        device, dtype, args.batch, args.seq, args.hidden, args.batches
    )
    source_bytes = _unique_storage_bytes(cache)
    print(
        f"device={args.device} dtype={args.dtype} shape=[{args.batch}, {args.seq}, "
        f"{args.hidden}] batches={args.batches} source={source_bytes / MIB:.2f} MiB"
    )

    modes = ["baseline", "candidate"] if args.mode == "both" else [args.mode]
    for mode in modes:
        result = _measure(cache, mode, args.rounds, args.warmup, device)
        print(
            f"{mode:9s} peak_delta={result['peak_delta_mib']:8.2f} MiB "
            f"({result['peak_delta_min_mib']:.2f}-{result['peak_delta_max_mib']:.2f}) "
            f"extra_storage={result['extra_unique_storage_mib']:8.2f} MiB "
            f"latency_median={result['latency_median_ms']:7.2f} ms "
            f"({result['latency_min_ms']:.2f}-{result['latency_max_ms']:.2f})"
        )


if __name__ == "__main__":
    main()
