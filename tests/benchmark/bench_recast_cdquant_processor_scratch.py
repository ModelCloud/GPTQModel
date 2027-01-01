# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak scratch and latency for ReCast/CDQuant processor replay paths.

Run from one tree with ``PYTHONPATH`` pointing at that tree.  Use two
worktrees and alternate process invocations to compare the same scenarios
before and after a change:

    PYTHONPATH=<tree> python \
        tests/benchmark/bench_recast_cdquant_processor_scratch.py \
        --threads 8 --json-out /tmp/result.json
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import threading
import time
import weakref

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.cdquant_processor import CDQuantProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.recast_processor import ReCastProcessor
from gptqmodel.nn_modules.qlinear.recast import ReCastLinear
from gptqmodel.quantization import cdquant as cdquant_mod
from gptqmodel.quantization.config import (
    FORMAT,
    CalibrationConfig,
    CDQuantConfig,
    ReCastConfig,
)
from gptqmodel.quantization.recast import (
    finalize_recast_quantization,
    initialize_recast_grid,
)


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
        self.peak = max(
            self.peak, sum(size for _, size in self._refs.values())
        )

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


class _Block(nn.Module):
    def __init__(self, dim, dtype=torch.bfloat16):
        super().__init__()
        self.norm = nn.LayerNorm(dim, dtype=dtype)
        self.a = nn.Linear(dim, dim, bias=True, dtype=dtype)
        self.b = nn.Linear(dim, dim, bias=True, dtype=dtype)
        self.c = nn.Linear(dim, dim, bias=True, dtype=dtype)

    def forward(self, hidden):
        return self.c(self.b(self.a(self.norm(hidden))))


class _ReCastTask:
    def __init__(self, named, qcfg):
        self._named_module = named
        self.qcfg = qcfg


class _CDQuantTask:
    def __init__(self, result):
        self.result = result
        self.nsamples = 2

    def quantize(self):
        return self.result, 0.0, 0.0

    def free(self):
        pass


def _make_recast_processor(block, qcfg, layer_index=0):
    processor = ReCastProcessor.__new__(ReCastProcessor)
    processor._recast_lock = threading.Lock()
    processor.qcfg = qcfg
    processor.tasks = {}
    for name, child in block.named_modules():
        if not isinstance(child, nn.Linear):
            continue
        named = NamedModule(
            child, name, f"model.layers.{layer_index}.{name}", layer_index
        )
        processor.tasks[named.name] = _ReCastTask(named, qcfg)
    processor._recast_pristine = {layer_index: block}
    processor._recast_layer_state = {}
    processor._recast_noisy_input_by_layer = {}
    processor._recast_results_by_layer = {}
    processor._recast_shaped = {}
    processor._recast_model = None
    processor.inputs_cache = None
    return processor


def _shape_scenario_setup(device):
    torch.manual_seed(707)
    dim, seq = 2048, 16
    block = _Block(dim).to(device)
    hidden = torch.randn(1, seq, dim, dtype=torch.bfloat16, device=device)
    with torch.inference_mode():
        target = block(hidden)
    qcfg = ReCastConfig(
        bits=2,
        group_size=64,
        quantizer="rtn",
        steps=1,
        prefix_width=0,
        micro_batch=1,
        learning_rate=1e-4,
    )
    processor = _make_recast_processor(block, qcfg)
    processor._recast_layer_state[0] = {
        "inputs": [[hidden]],
        "kwargs": [{}],
        "targets": [[target]],
        "layer": block,
        "position_ids": [None],
        "attention_masks": None,
    }
    return block, hidden, target, processor


def _run_shape(processor):
    processor._recast_shaped = {}
    processor._shape_layer(0)


def _prefix_scenario_setup(device):
    torch.manual_seed(808)
    dim, seq = 2048, 8
    layer0 = _Block(dim).to(device)
    layer1 = _Block(dim).to(device)
    qcfg = ReCastConfig(
        bits=2,
        group_size=64,
        quantizer="rtn",
        steps=1,
        prefix_width=1,
        micro_batch=1,
        learning_rate=1e-4,
    )
    results0 = {}
    mapping = {}
    for name in ("a", "b", "c"):
        linear = getattr(layer0, name)
        weight = linear.weight.detach().cpu().to(torch.float32)
        h = torch.ones(dim)
        grid = initialize_recast_grid(
            weight, h, bits=2, group_size=64, mode="signed"
        )
        result = finalize_recast_quantization(
            weight,
            grid.scales,
            grid.zeros,
            bits=2,
            group_size=64,
            mode="signed",
            quantizer="rtn",
        )
        result.scales = result.scales.to(torch.float16).cpu()
        result.codes = result.codes.cpu()
        full = f"model.layers.0.{name}"
        results0[name] = (full, result)
        qlinear = ReCastLinear(
            bits=2,
            in_features=dim,
            out_features=dim,
            group_size=64,
            sym=True,
            recast_mode="signed",
            bias=True,
            format=FORMAT.RECAST,
        )
        qlinear.pack(
            linear=copy.deepcopy(linear).cpu(), recast_result=result
        )
        qlinear.post_init()
        mapping[full] = qlinear
    processor = _make_recast_processor(layer1, qcfg, layer_index=1)
    x0 = torch.randn(1, seq, dim, dtype=torch.bfloat16, device=device)
    x1 = torch.randn(1, seq, dim, dtype=torch.bfloat16, device=device)
    with torch.inference_mode():
        y0 = layer0(x0)
        y1 = layer1(x1)
    processor._recast_pristine = {0: layer0, 1: layer1}
    processor._recast_layer_state = {
        0: {
            "inputs": [[x0]],
            "kwargs": [{}],
            "targets": [[y0]],
            "layer": layer0,
            "position_ids": [None],
            "attention_masks": None,
        },
        1: {
            "inputs": [[x1]],
            "kwargs": [{}],
            "targets": [[y1]],
            "layer": layer1,
            "position_ids": [None],
            "attention_masks": None,
        },
    }
    processor._recast_noisy_input_by_layer = {0: [[x0]], 1: [[x1]]}
    processor._recast_results_by_layer = {0: results0}

    class _Model:
        def get_submodule(self, name):
            return mapping[name]

    class _Wrapper:
        model = _Model()

    class _Inputs:
        branch_first_layer_inputs = {}

    processor._recast_model = _Wrapper()
    processor.inputs_cache = _Inputs()
    return processor, x0, x1, y0, y1


def _run_prefix(processor):
    processor._recast_shaped = {}
    processor._shape_layer(1)


def _cdquant_scenario_setup(device):
    rows, cols = 1024, 4096
    torch.manual_seed(1010)
    layer = nn.Linear(cols, rows, bias=False, dtype=torch.bfloat16).to(device)
    named = NamedModule(layer, "proj", "model.layers.0.proj", 0)
    original = layer.weight.detach().clone()
    replay = (original.float() * 0.9).to(torch.bfloat16)
    result = cdquant_mod.CDQuantQuantResult(
        codes=torch.zeros((rows, cols // 4), dtype=torch.uint8, device=device),
        scales=torch.ones(
            (rows, cols // 8), dtype=torch.float16, device=device
        ),
        offsets=torch.ones(
            (rows, cols // 8), dtype=torch.float16, device=device
        ),
        quantized_weight=replay,
        in_features=cols,
        out_features=rows,
        bits=2,
        group_size=8,
    )
    processor = CDQuantProcessor(
        tokenizer=None,
        qcfg=CDQuantConfig(bits=2, group_size=8),
        calibration=CalibrationConfig(),
    )
    processor.calculate_w_wq_diff = True
    processor.record_stat_row = lambda *args, **kwargs: None
    processor.tasks[named.name] = _CDQuantTask(result)
    return processor, named, original, replay, result


def _run_cdquant(processor, named, result, replay):
    result.quantized_weight = replay
    processor.process(named)


def _measure_peak(device, fn, ignore):
    probe = _LiveBytesProbe(ignore=ignore)
    cuda_peak = None
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
    with probe:
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
        cuda_peak = torch.cuda.max_memory_allocated() - baseline
    return probe.peak, cuda_peak


def _measure_time(device, fn, *, warmup=1, repeats=3):
    for _ in range(warmup):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples) * 1000.0


def run_scenarios(device, threads):
    torch.set_num_threads(threads)
    results = {}

    block, hidden, target, processor = _shape_scenario_setup(device)
    ignore = tuple(block.parameters()) + (hidden, target)
    peak, cuda_peak = _measure_peak(
        device, lambda: _run_shape(processor), ignore
    )
    latency = _measure_time(device, lambda: _run_shape(processor))
    results["recast_shape_layer"] = {
        "peak_bytes": peak,
        "cuda_peak_bytes": cuda_peak,
        "median_ms": latency,
    }

    processor, x0, x1, y0, y1 = _prefix_scenario_setup(device)
    ignore = tuple(processor._recast_pristine[0].parameters()) + tuple(
        processor._recast_pristine[1].parameters()
    ) + (x0, x1, y0, y1)
    peak, cuda_peak = _measure_peak(
        device, lambda: _run_prefix(processor), ignore
    )
    latency = _measure_time(device, lambda: _run_prefix(processor))
    results["recast_prefix_layer"] = {
        "peak_bytes": peak,
        "cuda_peak_bytes": cuda_peak,
        "median_ms": latency,
    }

    processor, named, original, replay, result = _cdquant_scenario_setup(
        device
    )
    ignore = (
        original,
        named.weight,
        replay,
        result.codes,
        result.scales,
        result.offsets,
    )
    peak, cuda_peak = _measure_peak(
        device,
        lambda: _run_cdquant(processor, named, result, replay),
        ignore,
    )
    latency = _measure_time(
        device,
        lambda: _run_cdquant(processor, named, result, replay),
        repeats=3,
    )
    results["cdquant_diff"] = {
        "peak_bytes": peak,
        "cuda_peak_bytes": cuda_peak,
        "median_ms": latency,
    }
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    payload = {
        "device": args.device,
        "threads": args.threads,
        "scenarios": run_scenarios(args.device, args.threads),
    }
    text = json.dumps(payload, indent=2)
    print(text)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")


if __name__ == "__main__":
    main()
