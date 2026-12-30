#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure EoRA and LoRA adapter transient memory and latency.

Run the same command on the baseline and candidate trees.  The EoRA rows
measure ``eora_compute_lora`` and ``EoraProcessor.process``; the LoRA rows
measure ``Lora.apply`` for decode and prefill token counts.  Peak memory is the
live allocator delta around the measured call, excluding resident inputs;
latency is the median synchronized call after warmup.

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_eora_adapter_memory.py --device cuda:0
"""

from __future__ import annotations

import argparse
import hashlib
import statistics
import threading
import time
import types
import weakref
from functools import partial

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.adapter.adapter import Lora
from gptqmodel.eora.eora import eora_compute_lora
from gptqmodel.looper.eora_processor import EoraProcessor


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Track peak live storage bytes created inside one call (CPU fallback)."""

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

    def live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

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

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _digest(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()[:12]


def _peak_bytes(device: torch.device, run, ignore=()):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        result = run()
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline
        del result
        torch.cuda.empty_cache()
        return peak
    probe = _LiveBytesProbe(ignore)
    with probe:
        result = run()
    del result
    return probe.peak


def _median_ms(device: torch.device, run, iters: int, warmup: int) -> float:
    for _ in range(warmup):
        result = run()
        del result
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    samples = []
    for _ in range(iters):
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = run()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))
        else:
            start = time.perf_counter()
            result = run()
            samples.append((time.perf_counter() - start) * 1000.0)
        del result
    return statistics.median(samples)


def _measure_eora_compute(device, height, rank, iters, warmup):
    torch.manual_seed(0)
    w_wq_delta = torch.randn(height, height, dtype=torch.float32, device=device)
    covariance = torch.randn(height, height, dtype=torch.float32, device=device)
    covariance = covariance @ covariance.T

    def run():
        return eora_compute_lora(
            w_wq_delta=w_wq_delta,
            name="bench",
            eigen_scaling_diag_matrix=covariance,
            rank=rank,
            dtype=torch.bfloat16,
            device=device,
        )

    peak = _peak_bytes(device, run, ignore=(w_wq_delta, covariance))
    latency = _median_ms(device, run, iters, warmup)
    A, B = run()
    return peak / MIB, latency, _digest(A, B)


def _measure_eora_process(device, height, rank, iters, warmup):
    def make_fixture():
        torch.manual_seed(0)
        module = torch.nn.Module()
        module.weight = torch.nn.Parameter(torch.empty(height, height, dtype=torch.bfloat16, device=device))
        covariance = torch.randn(height, height, dtype=torch.float32, device=device)
        covariance = covariance @ covariance.T
        w_wq_diff = torch.randn(height, height, dtype=torch.float32, device=device)
        wq = torch.randn(height, height).to(dtype=torch.bfloat16)
        processor = object.__new__(EoraProcessor)
        processor.lock = threading.Lock()
        processor._segment_accumulators = {"layer.proj": {device: {"total": covariance, "token_count": 1}}}
        processor._module_target_devices = {"layer.proj": device}
        processor.eora_compute_lora = eora_compute_lora
        processor.draw_progress = lambda *args, **kwargs: None
        processor.record_stat_row = lambda *args, **kwargs: None
        processor.results = {}
        named_module = types.SimpleNamespace(
            name="layer.proj",
            full_name="layer.proj",
            module_dtype=torch.bfloat16,
            weight=module.weight,
            state={"w_wq_diff": w_wq_diff, "wq": wq},
            adapter_cfg=Lora(rank=rank),
        )
        return processor, named_module, module, w_wq_diff, covariance, wq

    processor, named_module, *_ = make_fixture()
    peak = _peak_bytes(device, partial(processor.process, named_module, device=device))
    del named_module, processor

    latencies = []
    for _ in range(max(2, iters)):
        processor, named_module, *_ = make_fixture()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            processor.process(named_module, device=device)
            end.record()
            end.synchronize()
            latencies.append(start.elapsed_time(end))
        else:
            start = time.perf_counter()
            processor.process(named_module, device=device)
            latencies.append((time.perf_counter() - start) * 1000.0)
        del named_module, processor
    return peak / MIB, statistics.median(latencies)


def _measure_lora_apply(device, rows, in_features, out_features, rank, iters, warmup):
    torch.manual_seed(0)
    dtype = torch.bfloat16
    x = torch.randn(rows, in_features, dtype=dtype, device=device)
    out = torch.randn(rows, out_features, dtype=dtype, device=device)
    lora_a = torch.randn(in_features, rank, dtype=dtype, device=device)
    lora_b = torch.randn(rank, out_features, dtype=dtype, device=device)
    adapter = Lora(rank=rank, lora_A=lora_a, lora_B=lora_b)
    adapter._forward_dtype = dtype
    adapter._lora_a_dtype = dtype
    adapter._lora_b_dtype = dtype
    adapter._lora_scale_folded = True

    def run():
        return adapter.apply(x, out)

    peak = _peak_bytes(device, run, ignore=(x, out, lora_a, lora_b))
    latency = _median_ms(device, run, iters, warmup)
    result = run()
    return peak / MIB, latency, _digest(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--eora-height", type=int, default=1024)
    parser.add_argument("--rows", type=str, default="1,128,2048")
    parser.add_argument("--features", type=int, default=4096)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"device={device} eora_height={args.eora_height} features={args.features} rank={args.rank}")

    peak, latency, digest = _measure_eora_compute(device, args.eora_height, args.rank, args.iters, args.warmup)
    print(f"eora_compute_lora peak={peak:.1f} MiB latency={latency:.2f} ms digest={digest}")

    peak, latency = _measure_eora_process(device, args.eora_height, args.rank, args.iters, args.warmup)
    print(f"eora_processor_process peak={peak:.1f} MiB latency={latency:.2f} ms")

    for rows in (int(item) for item in args.rows.split(",")):
        peak, latency, digest = _measure_lora_apply(
            device, rows, args.features, args.features, args.rank, args.iters, args.warmup
        )
        print(f"lora_apply rows={rows} peak={peak:.1f} MiB latency={latency:.2f} ms digest={digest}")


if __name__ == "__main__":
    main()
