#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure FEED chunk and producer amax scratch peaks and latency.

Run the same command on the baseline and candidate checkouts.  Peak memory is
the synchronized ``torch.cuda.max_memory_allocated`` delta on CUDA and the
live-storage peak of a ``TorchDispatchMode`` probe on CPU (pre-allocated
inputs excluded).  Latency is the median wall-clock time per call after
warmup.

Usage:
    PYTHONPATH=. /root/venv/bin/python scripts/bench_calibration_scratch.py --device cpu --iters 5
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_calibration_scratch.py --device cuda:0 --iters 10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.quantization.activation_calibration import BoundaryMaximum
from gptqmodel.quantization.feed import FeedStats, iter_feed_chunks
from gptqmodel_torch.nn import rms_norm_with_float32_gain


MIB = 1024 * 1024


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
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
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
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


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
    with _LiveBytesProbe(inputs) as probe:
        result = fn()
    del result
    return probe.peak


def _median_ms(device, fn, *, warmup, iters):
    for _ in range(warmup):
        fn()
    _sync(device)
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        fn()
        _sync(device)
        samples.append((time.perf_counter() - start) * 1e3)
    return statistics.median(samples)


def _feed_setup(device):
    experts, hidden, chunk_rows = 48, 4096, 2048
    generator = torch.Generator(device="cpu").manual_seed(1203)
    weight = (
        torch.randn((experts, hidden), generator=generator, dtype=torch.float32)
        * 0.02
    ).to(device=device, dtype=torch.bfloat16)
    gain = torch.ones(hidden, dtype=torch.float32, device=device)

    class _Router(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = weight
            self.top_k = 1

        def forward(self, hidden_states):
            return torch.zeros(
                (hidden_states.shape[0], experts),
                dtype=torch.bfloat16,
                device=hidden_states.device,
            )

    def norm(hidden_states):
        return rms_norm_with_float32_gain(hidden_states, weight=gain, eps=1e-6)

    def run():
        stats = FeedStats()
        chunk = next(
            iter_feed_chunks(
                _Router(), norm, torch.bfloat16, chunk_rows, stats=stats
            )
        )
        return chunk, stats

    def digest(result):
        chunk, stats = result
        digest = hashlib.sha256()
        for tensor in (
            chunk.targets, chunk.vectors, chunk.selected, chunk.hit
        ):
            digest.update(
                tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
            )
        digest.update(repr((
            stats.zero_difference_count,
            stats.candidate_count,
            stats.chunk_count,
            stats.hit_count,
        )).encode())
        return digest.hexdigest()

    return (weight, gain), run, digest


def _producer_setup(device):
    rows, width = 4096, 4096
    generator = torch.Generator(device="cpu").manual_seed(1204)
    value = torch.randn((rows, width), generator=generator).to(
        device=device, dtype=torch.bfloat16
    )

    def run():
        maximum = BoundaryMaximum()
        maximum.observe(value)
        return maximum

    def digest(result):
        return f"{result.amax!r}:{result.tokens}:{result.calls}"

    return (value,), run, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument(
        "--scenarios",
        default="feed_chunk,producer_amax",
        help="comma-separated scenario names",
    )
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(4)
    scenarios = {
        "feed_chunk": _feed_setup,
        "producer_amax": _producer_setup,
    }
    for name in args.scenarios.split(","):
        setup = scenarios[name]
        inputs, run, digest = setup(device)
        peak = _peak_bytes(device, inputs, run)
        latency = _median_ms(
            device, run, warmup=args.warmup, iters=args.iters
        )
        result = run()
        print(json.dumps({
            "scenario": name,
            "device": str(device),
            "peak_mib": round(peak / MIB, 3),
            "median_ms": round(latency, 4),
            "digest": digest(result),
        }), flush=True)
        del inputs, result


if __name__ == "__main__":
    main()
