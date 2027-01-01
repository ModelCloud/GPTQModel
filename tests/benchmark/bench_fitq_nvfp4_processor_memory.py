# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak transient memory and alternating latency for FITQ/NVFP4 processor staging.

The ``old`` arm reproduces the pre-change processor expressions; the ``new``
arm calls the current processor.  Both arms run in one process through
``scripts.bench_ab`` so GPU clock changes cancel.  Run from the repository root
with ``PYTHONPATH=.``.
"""

from __future__ import annotations

import argparse
import json
import threading
import weakref
from types import SimpleNamespace

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.fitq_processor import FITQProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.nvfp4_processor import NVFP4Processor
from gptqmodel.quantization.config import (
    CalibrationConfig,
    FITQConfig,
    NVFP4Config,
)
from gptqmodel.quantization.fitq import FITQQuantResult
from gptqmodel.quantization.nvfp4 import NVFP4PackedWeights, NVFP4QuantResult
from gptqmodel.utils.model import move_to
from gptqmodel.utils.torch import CPU
from scripts.bench_ab import ab, format_result


MIB = 1 << 20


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


class _Task:
    nsamples = 1

    def __init__(self, result_factory):
        self._result_factory = result_factory
        self.qcfg = SimpleNamespace(damp_percent=0.0)

    def quantize(self):
        return self._result_factory(), 0.0, 0.0

    def free(self):
        pass


def _named(module, name="proj"):
    return NamedModule(module, name=name, full_name=f"model.{name}", layer_index=0)


def _noop(*args, **kwargs):
    del args, kwargs


def _old_fitq_process(processor, module):
    del processor
    task = module._bench_task
    result, duration, avg_loss = task.quantize()
    nsamples = task.nsamples
    try:
        pass
    finally:
        task.free()
    replay_wq = result.quantized_weight
    if getattr(module.module, "nf", None) is not None:
        replay_wq = replay_wq.t()
    if module._bench_calculate_diff:
        w_wq_diff = (
            module.weight.data.to(dtype=torch.float32)
            - replay_wq.to(dtype=torch.float32)
        )
    else:
        w_wq_diff = None
    result.streams = move_to(result.streams, device=CPU)
    result.s_row = move_to(result.s_row, device=CPU)
    result.sign_in = move_to(result.sign_in, device=CPU)
    result.sign_out = move_to(result.sign_out, device=CPU)
    result.quantized_weight = None
    with module._bench_lock:
        module.state["fitq_result"] = result
        if module._bench_calculate_diff:
            module.state["w_wq_diff"] = w_wq_diff
            module.state["wq"] = replay_wq.detach().to(device=CPU, copy=True)
    module.weight.data = replay_wq
    del duration, avg_loss, nsamples


def _old_nvfp4_process(processor, module):
    del processor
    task = module._bench_task
    result, duration, avg_loss = task.quantize()
    try:
        pass
    finally:
        task.free()
    replay_weight = result.weight.to(
        dtype=module.weight.dtype, device=module.weight.device
    )
    if getattr(module.module, "nf", None) is not None:
        replay_weight = replay_weight.T.contiguous()
    if module._bench_calculate_diff:
        w_wq_diff = module.weight.data.to(torch.float32) - replay_weight.to(torch.float32)
    else:
        w_wq_diff = None
    packed = NVFP4PackedWeights(
        packed=move_to(result.packed, device=CPU),
        scale_codes=move_to(result.scale_codes, device=CPU),
        global_scale=move_to(result.global_scale, device=CPU),
    )
    with module._bench_lock:
        module.state["nvfp4_result"] = packed
        if module._bench_calculate_diff:
            module.state["w_wq_diff"] = w_wq_diff
            module.state["wq"] = replay_weight.detach().to(device=CPU, copy=True)
    module.weight.data = replay_weight
    del duration, avg_loss


def _make_fitq(device, dtype, rows, cols, old):
    linear = nn.Linear(cols, rows, bias=False, dtype=dtype, device=device)
    generator = torch.Generator(device=device).manual_seed(101)
    source = torch.randn((rows, cols), generator=generator, dtype=dtype, device=device)
    replay = torch.randn((rows, cols), generator=generator, dtype=dtype, device=device)
    linear.weight.data.copy_(source)
    named = _named(linear)
    named._bench_task = _Task(
        lambda: FITQQuantResult(
            code="t3",
            unit=0.5,
            streams=torch.zeros((1, 1), dtype=torch.int32),
            s_row=torch.zeros(1, dtype=torch.float16),
            sign_in=torch.zeros(1, dtype=torch.int32),
            sign_out=torch.zeros(1, dtype=torch.int32),
            rot_in=1,
            rot_out=1,
            quantized_weight=replay,
            stats={"damp": 0.0},
        )
    )
    named._bench_calculate_diff = True
    named._bench_lock = threading.RLock()
    processor = FITQProcessor(
        tokenizer=None,
        qcfg=FITQConfig(),
        calibration=CalibrationConfig(),
        calculate_w_wq_diff=True,
    )
    processor.draw_progress = _noop
    processor.record_stat_row = _noop
    processor.tasks["proj"] = named._bench_task
    ignore = (source, named.weight.data, replay)
    fn = (lambda: _old_fitq_process(processor, named)) if old else (lambda: FITQProcessor.process(processor, named))
    return fn, ignore, named


def _make_nvfp4(device, dtype, rows, cols, old):
    linear = nn.Linear(cols, rows, bias=False, dtype=dtype, device=device)
    generator = torch.Generator(device=device).manual_seed(103)
    source = torch.randn((rows, cols), generator=generator, dtype=dtype, device=device)
    replay = torch.randn((rows, cols), generator=generator, dtype=torch.float32, device=device)
    packed = torch.zeros((rows, cols // 2), dtype=torch.uint8, device=device)
    scale_codes = torch.zeros((rows, cols // 16), dtype=torch.uint8, device=device)
    global_scale = torch.ones((), dtype=torch.float32, device=device)
    linear.weight.data.copy_(source)
    named = _named(linear)
    named._bench_task = _Task(
        lambda: NVFP4QuantResult(
            weight=replay,
            packed=packed,
            scale_codes=scale_codes,
            global_scale=global_scale,
            stats=None,
        )
    )
    named._bench_calculate_diff = True
    named._bench_lock = threading.RLock()
    processor = NVFP4Processor(
        tokenizer=None,
        qcfg=NVFP4Config(),
        calibration=CalibrationConfig(),
        calculate_w_wq_diff=True,
    )
    processor.draw_progress = _noop
    processor.record_stat_row = _noop
    processor.tasks["proj"] = named._bench_task
    ignore = (source, named.weight.data, replay, packed, scale_codes, global_scale)
    fn = (lambda: _old_nvfp4_process(processor, named)) if old else (lambda: NVFP4Processor.process(processor, named))
    return fn, ignore, named


def _measure(fn, ignore, device):
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated(device)
    probe = _LiveBytesProbe(ignore)
    with probe:
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
        cuda_peak = (torch.cuda.max_memory_allocated(device) - baseline) / MIB
    else:
        cuda_peak = None
    return probe.peak / MIB, cuda_peak


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("fitq", "nvfp4", "both"), default="both")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--cols", type=int, default=2048)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    methods = ("fitq", "nvfp4") if args.method == "both" else (args.method,)
    report = {}
    for method in methods:
        make = _make_fitq if method == "fitq" else _make_nvfp4
        old_fn, old_ignore, old_named = make(device, dtype, args.rows, args.cols, old=True)
        new_fn, new_ignore, new_named = make(device, dtype, args.rows, args.cols, old=False)
        old_peak, old_cuda = _measure(old_fn, old_ignore, device)
        new_peak, new_cuda = _measure(new_fn, new_ignore, device)
        # Restore each arm to a single clean pass before timing.
        old_named.state.clear()
        new_named.state.clear()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        result = ab(
            old_fn,
            new_fn,
            rounds=args.rounds,
            iters=args.iters,
            warmup=args.warmup,
            warm_gpu_seconds=0.0 if device.type != "cuda" else 1.0,
            sync=(lambda: torch.cuda.synchronize()) if device.type == "cuda" else (lambda: None),
        )
        report[method] = {
            "old_live_peak_mib": old_peak,
            "new_live_peak_mib": new_peak,
            "old_cuda_peak_mib": old_cuda,
            "new_cuda_peak_mib": new_cuda,
            "old_median_ms": result.baseline.median * 1000.0,
            "new_median_ms": result.candidate.median * 1000.0,
            "noise_floor": result.noise_floor,
            "verdict": result.verdict(),
        }
        print(format_result(method, result), flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
