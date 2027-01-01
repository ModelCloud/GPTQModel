# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak scratch and latency for DuQuant processor, fit and effective-weight paths.

Run the same command from two worktrees (pre-change and candidate) and
alternate invocations to compare one scenario at a time:

    PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 /root/venv/bin/python \
        tests/benchmark/bench_duquant_processor_scratch.py \
        --device cuda:0 --repeats 5 --json-out /tmp/duquant.json
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
import weakref
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.duquant_processor import DuQuantProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.nn_modules.hooked_linear import HookedLinear
from gptqmodel.nn_modules.qlinear.duquant import DuQuantLinear
from gptqmodel.quantization.config import CalibrationConfig, DuQuantConfig
from gptqmodel.quantization.duquant import (
    DuQuant,
    DuQuantResult,
    fit_duquant,
)
from gptqmodel.quantization.duquant_codec import LAYOUT_VERSION


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops during one call."""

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


def _manual_result(device, rows=4096, columns=4096, block_size=128):
    generator = torch.Generator(device="cpu").manual_seed(61)
    codes = torch.randint(
        0, 256, (rows, (columns + 1) // 2), generator=generator, dtype=torch.uint8
    )
    delta = (torch.rand(rows, generator=generator) * 0.1 + 0.01).to(torch.float16)
    zero = torch.randint(-8, 8, (rows,), generator=generator, dtype=torch.int16)
    return DuQuantResult(
        codes=codes.to(device),
        delta=delta.to(device),
        zero=zero.to(device),
        smooth_scale=torch.ones(columns, dtype=torch.float16, device=device),
        perm=torch.arange(columns, dtype=torch.int32, device=device),
        rotations=torch.empty((0, 1, block_size, block_size), dtype=torch.float16, device=device),
        in_features=columns,
        out_features=rows,
        bits=4,
        activation_bits=4,
        block_size=block_size,
        shared_rotation=False,
        layout_version=LAYOUT_VERSION,
        alpha=0.6,
        clip_ratio_weight=0.8,
        clip_ratio_activation=0.9,
        max_rotation_steps=0,
        permutation_rounds=0,
        rotation_seed=0,
        smoothing=False,
        stats={},
    )


def _fit_case(device, *, rotation):
    torch.manual_seed(1)
    weight = torch.randn(4096, 4096, device=device)
    activations = torch.randn(512 if rotation else 64, 4096, device=device)
    kwargs = (
        {"max_rotation_steps": 2, "permutation_rounds": 1, "smoothing": True}
        if rotation
        else {"max_rotation_steps": 0, "permutation_rounds": 0, "smoothing": False}
    )
    return lambda: fit_duquant(weight, activations, block_size=128, **kwargs), (weight, activations)


def _effective_case(device):
    result = _manual_result(device)
    module = DuQuantLinear(
        bits=result.bits,
        in_features=result.in_features,
        out_features=result.out_features,
        bias=False,
        block_size=result.block_size,
        shared_rotation=result.shared_rotation,
        activation_bits=result.activation_bits,
        clip_ratio_activation=result.clip_ratio_activation,
        layout_version=result.layout_version,
        dtype=torch.float16,
    )
    module.pack(duquant_result=result)
    module = module.to(device)
    resident = tuple(
        tensor for tensor in module.buffers() if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
    )
    return (lambda: module.effective_weight(torch.float16)), resident


def _processor_case(device):
    rows, columns = 4096, 4096
    linear = torch.nn.Linear(columns, rows, bias=True, dtype=torch.bfloat16, device=device)
    named = NamedModule(HookedLinear.from_linear(linear), "proj", "proj", 0)
    qcfg = DuQuantConfig(block_size=128, max_rotation_steps=0, permutation_rounds=0, smoothing=False)
    processor = DuQuantProcessor(
        tokenizer=None,
        qcfg=qcfg,
        calibration=CalibrationConfig(),
        calculate_w_wq_diff=True,
    )
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    processor.preprocess(named)
    task = processor.tasks["proj"]
    task.free = lambda: None
    task.nsamples = 4
    result = _manual_result(device, rows=rows, columns=columns)
    task.quantize = lambda: (result, 0.0, 0.0)
    return (lambda: processor.process(named)), (named.weight,)


def _quantize_case(device):
    rows, columns = 2048, 4096
    torch.manual_seed(5)
    linear = torch.nn.Linear(columns, columns, bias=False, dtype=torch.float32, device=device)
    qcfg = DuQuantConfig(block_size=128, max_rotation_steps=0, permutation_rounds=0, smoothing=False)
    task = DuQuant(linear, qcfg)
    calibration = torch.randn(rows, columns, dtype=torch.float32)
    task._rows = calibration
    task.nsamples = rows
    task.total_rows_seen = rows
    return (lambda: task.quantize()), (linear.weight, calibration)


def _add_batch_case(device):
    torch.manual_seed(4)
    linear = torch.nn.Linear(4096, 8, bias=False, dtype=torch.bfloat16, device=device)
    qcfg = DuQuantConfig(block_size=128, max_rotation_steps=0, permutation_rounds=0, smoothing=False)
    task = DuQuant(linear, qcfg)
    x = torch.randn(8192, 4096, dtype=torch.bfloat16, device=device)
    return (lambda: task.add_batch(x)), (x,)


SCENARIOS = {
    "fit_no_rotation": lambda device: _fit_case(device, rotation=False),
    "fit_rotation": lambda device: _fit_case(device, rotation=True),
    "effective_fp16": _effective_case,
    "processor_diff": _processor_case,
    "quantize_rows": _quantize_case,
    "add_batch": _add_batch_case,
}


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _measure_peak(device, make_fn):
    if torch.device(device).type == "cuda":
        fn, ignore = make_fn(device)
        warm = fn()
        del warm, fn, ignore
        gc.collect()
        torch.cuda.empty_cache()
        fn, ignore = make_fn(device)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        before = torch.cuda.memory_allocated(device)
        probe = _LiveBytesProbe(ignore)
        with probe:
            out = fn()
        torch.cuda.synchronize(device)
        cuda_peak = torch.cuda.max_memory_allocated(device) - before
        del out
        gc.collect()
        torch.cuda.empty_cache()
        return probe.peak, cuda_peak

    fn, ignore = make_fn(device)
    probe = _LiveBytesProbe(ignore)
    with probe:
        out = fn()
    del out
    gc.collect()
    return probe.peak, 0


def _measure_latency(device, make_fn, ignore, repeats):
    times = []
    for index in range(repeats):
        fn, resident = make_fn(device)
        del resident
        _sync(device)
        start = time.perf_counter()
        out = fn()
        _sync(device)
        elapsed = time.perf_counter() - start
        del out
        gc.collect()
        if index:
            times.append(elapsed * 1000.0)
    return times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    parser.add_argument("--json-out")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    results = {}
    for name in args.scenarios.split(","):
        make_fn = SCENARIOS[name]
        live_peak, cuda_peak = _measure_peak(args.device, make_fn)
        gc.collect()
        if torch.device(args.device).type == "cuda":
            torch.cuda.empty_cache()
        samples = _measure_latency(args.device, make_fn, (), args.repeats)
        results[name] = {
            "live_peak_mib": live_peak / MIB,
            "cuda_peak_mib": cuda_peak / MIB,
            "latency_ms": statistics.median(samples) if samples else 0.0,
            "latency_samples_ms": samples,
        }
        print(
            f"{name}: live_peak={results[name]['live_peak_mib']:.2f} MiB "
            f"cuda_peak={results[name]['cuda_peak_mib']:.2f} MiB "
            f"median={results[name]['latency_ms']:.2f} ms"
        )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
