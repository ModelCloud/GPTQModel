#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A/B QUIK processor EoRA diff and replay-weight scratch.

The baseline arms reproduce the pre-change processor in one process:
``module.weight.float() - replay_wq.float()`` materializes two FP32 operand
casts and the result plane, and EoRA's ``wq`` state copies the full replay
weight to host.  The candidate arm uses ``QuikProcessor._w_minus_wq_fp32``
and reuses the live replay storage for EoRA.

Run from the repository root:

    python -m scripts.bench_quik_processor_scratch --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import threading
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.quik_processor import QuikProcessor
from gptqmodel.quantization.quik import QUIKQuantResult
from gptqmodel.utils.torch import CPU
from scripts.bench_ab import ab


MIB = 1 << 20
_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


class _LiveBytesProbe(TorchDispatchMode):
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


def _peak_bytes(device, run, ignore=()) -> int:
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        result = run()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        del result
        torch.cuda.empty_cache()
        return peak
    probe = _LiveBytesProbe(ignore)
    with probe:
        result = run()
    del result
    return probe.peak


class _FakeTask:
    def __init__(self, result, nsamples=4):
        self.result = result
        self.nsamples = nsamples

    def quantize(self):
        return self.result, 0.0125, 0.03125

    def free(self):
        pass


def _make_processor(calculate_w_wq_diff=True):
    processor = QuikProcessor.__new__(QuikProcessor)
    processor.calculate_w_wq_diff = calculate_w_wq_diff
    processor.lock = threading.RLock()
    processor.tasks = {}
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    return processor


def _make_payload(size, kept, device, dtype, seed, replay):
    generator = torch.Generator().manual_seed(seed)
    codes = torch.randint(
        -8,
        8,
        (size, size - kept),
        generator=generator,
        dtype=torch.int8,
    ).to(device)
    scales = (torch.rand(size, generator=generator) * 0.05 + 0.01).to(device=device, dtype=dtype)
    kept_weight = (torch.randn(size, kept, generator=generator) * 0.2).to(device=device, dtype=dtype)
    perm = torch.randperm(size, generator=generator).to(device=device, dtype=torch.int32)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm.long()] = torch.arange(size, dtype=torch.int32, device=device)
    rows_sum = codes.sum(dim=1, dtype=torch.int64).float() * scales.float()
    return QUIKQuantResult(
        codes=codes,
        scales=scales,
        kept_weight=kept_weight,
        perm=perm,
        inv_perm=inv_perm,
        rows_sum=rows_sum,
        quantized_weight=replay,
        in_features=size,
        out_features=size,
        bits=4,
        kept_columns=kept,
        activation_bits=16,
        stats={"damp": 0.01},
    )


def _clone_result(payload, replay):
    return QUIKQuantResult(
        codes=payload.codes,
        scales=payload.scales,
        kept_weight=payload.kept_weight,
        perm=payload.perm,
        inv_perm=payload.inv_perm,
        rows_sum=payload.rows_sum,
        quantized_weight=replay,
        in_features=payload.in_features,
        out_features=payload.out_features,
        bits=payload.bits,
        kept_columns=payload.kept_columns,
        activation_bits=payload.activation_bits,
        layout_version=payload.layout_version,
        stats=dict(payload.stats),
    )


def _legacy_diff(source, target):
    return source.to(dtype=torch.float32) - target.to(dtype=torch.float32)


def _candidate_diff(source, target):
    return QuikProcessor._w_minus_wq_fp32(source, target)


def _legacy_process(processor, module):
    processor.draw_progress(f"Quantizing {module.name} in layer")
    task = processor.tasks[module.name]
    try:
        result, duration, avg_loss = task.quantize()
        nsamples = task.nsamples
    finally:
        task.free()

    replay_wq = processor._replay_weight(module, result.quantized_weight)
    w_wq_diff = (
        module.weight.data.to(dtype=torch.float32)
        - replay_wq.to(dtype=torch.float32)
    )

    result = processor._result_to_cpu(result)

    with processor.lock:
        module.state["quik_result"] = result
        module.state["w_wq_diff"] = w_wq_diff
        module.state["wq"] = replay_wq.detach().to(device=CPU, copy=True)

    processor.record_stat_row(
        module,
        loss=avg_loss,
        nsamples=nsamples,
        damp=f"{result.stats.get('damp', 0.0):.5f}",
        duration=duration,
    )
    module.weight.data = replay_wq


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--kept", type=int, default=-1)
    parser.add_argument("--dtype", choices=sorted(_DTYPES), default="float16")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--diff-iters", type=int, default=30)
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = _DTYPES[args.dtype]
    size = args.size
    kept = max(1, size // 16) if args.kept < 0 else args.kept
    generator = torch.Generator().manual_seed(101)
    linear = torch.nn.Linear(size, size, bias=False, device=device, dtype=dtype)
    with torch.no_grad():
        linear.weight.copy_(
            (torch.randn(size, size, generator=generator) * 0.2).to(device=device, dtype=dtype)
        )
    source = linear.weight.detach().clone()
    replay = (torch.randn(size, size, generator=generator) * 0.2).to(device=device, dtype=dtype)
    payload = _make_payload(size, kept, device, dtype, 103, replay)
    named = NamedModule(linear, "proj", "model.layers.0.proj", layer_index=0)
    processor = _make_processor(True)
    ignored = (
        source,
        replay,
        payload.codes,
        payload.scales,
        payload.kept_weight,
        payload.perm,
        payload.inv_perm,
        payload.rows_sum,
    )

    def prepare(arm):
        named.state.clear()
        linear.weight.data = source
        processor.tasks["proj"] = _FakeTask(_clone_result(payload, replay))
        if arm == "baseline":
            _legacy_process(processor, named)
        else:
            processor.process(named)

    def run_diff(arm):
        if arm == "baseline":
            return _legacy_diff(source, replay)
        return _candidate_diff(source, replay)

    def run_snapshot(arm):
        if arm == "baseline":
            return replay.detach().to(device=CPU, copy=True)
        return replay.detach()

    sync = (lambda: torch.cuda.synchronize()) if device.type == "cuda" else None
    records = {}
    records["diff_peak_before"] = _peak_bytes(device, lambda: run_diff("baseline"), (source, replay)) / MIB
    records["diff_peak_after"] = _peak_bytes(device, lambda: run_diff("candidate"), (source, replay)) / MIB
    diff_result = ab(
        lambda: run_diff("baseline"),
        lambda: run_diff("candidate"),
        rounds=args.rounds,
        iters=args.diff_iters,
        warmup=3,
        sync=sync,
    )
    records["diff_before_ms"] = diff_result.baseline.median
    records["diff_after_ms"] = diff_result.candidate.median
    records["diff_noise_floor"] = diff_result.noise_floor
    records["diff_verdict"] = diff_result.verdict()

    # The host snapshot is a CPU allocation regardless of the source device.
    records["snapshot_peak_before"] = _peak_bytes(
        torch.device("cpu"), lambda: run_snapshot("baseline"), (replay,)
    ) / MIB
    records["snapshot_peak_after"] = _peak_bytes(
        torch.device("cpu"), lambda: run_snapshot("candidate"), (replay,)
    ) / MIB
    snap_result = ab(
        lambda: run_snapshot("baseline"),
        lambda: run_snapshot("candidate"),
        rounds=args.rounds,
        iters=args.diff_iters,
        warmup=3,
        sync=sync,
    )
    records["snapshot_before_ms"] = snap_result.baseline.median
    records["snapshot_after_ms"] = snap_result.candidate.median
    records["snapshot_noise_floor"] = snap_result.noise_floor
    records["snapshot_verdict"] = snap_result.verdict()

    def measure_process(arm):
        named.state.clear()
        linear.weight.data = source
        return _peak_bytes(device, lambda: prepare(arm), ignored)

    records["process_peak_before"] = measure_process("baseline") / MIB
    records["process_peak_after"] = measure_process("candidate") / MIB
    process_result = ab(
        lambda: prepare("baseline"),
        lambda: prepare("candidate"),
        rounds=args.rounds,
        iters=args.iters,
        warmup=1,
        sync=sync,
    )
    records["process_before_ms"] = process_result.baseline.median
    records["process_after_ms"] = process_result.candidate.median
    records["process_noise_floor"] = process_result.noise_floor
    records["process_verdict"] = process_result.verdict()

    for key, value in records.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else f"{key}: {value}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(records, handle, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
