#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A/B peak memory and latency for OWQ, QQQ and SqueezeLLM processor staging.

The baseline arm loads the pre-change checkout through ``--arm-root``; the
driver launches the baseline and candidate arms in alternating rounds so both
share GPU clock state without importing two ``gptqmodel`` copies in one
process.  Peak memory reports both the Torch-dispatch live-storage peak and the
CUDA ``max_memory_allocated`` delta above resident inputs; latency is the
median of per-round medians, with the measured round-to-round spread reported
as the noise floor.

Example on an idle GPU::

    CUDA_VISIBLE_DEVICES=4 /root/venv/bin/python \
        scripts/bench_processor_eora_scratch.py \
        --baseline-root /tmp/r22_eora_base --device cuda:0
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace


MIB = 1024 * 1024


def _live_probe_class():
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    class _LiveBytesProbeImpl(TorchDispatchMode):
        def __init__(self, ignore=()):
            super().__init__()
            self._tensors = {}
            self.peak = 0
            self._ignore = {
                tensor.untyped_storage().data_ptr()
                for tensor in ignore
                if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
            }

        def _live(self):
            for key in [
                key for key, ref in self._tensors.items() if ref() is None
            ]:
                del self._tensors[key]
            storages = {}
            for ref in self._tensors.values():
                tensor = ref()
                if tensor is None:
                    continue
                storage = tensor.untyped_storage()
                ptr = storage.data_ptr()
                if ptr in self._ignore:
                    continue
                storages[ptr] = storage.nbytes()
            return sum(storages.values())

        def _track(self, result):
            items = []
            pending = [result]
            while pending:
                value = pending.pop()
                if isinstance(value, torch.Tensor):
                    items.append(value)
                elif isinstance(value, dict):
                    pending.extend(value.values())
                elif isinstance(value, (tuple, list)):
                    pending.extend(value)
            for tensor in items:
                if tensor.numel() == 0:
                    continue
                if tensor.untyped_storage().data_ptr() in self._ignore:
                    continue
                self._tensors[id(tensor)] = weakref.ref(tensor)
            self.peak = max(self.peak, self._live())

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            self._track(result)
            return result

    return _LiveBytesProbeImpl


def _live_peak_mib(fn, ignore=()):
    probe = _live_probe_class()(ignore)
    with probe:
        result = fn()
    del result
    gc.collect()
    return probe.peak / MIB


def _cuda_peak_mib(fn, device, cleanup=None):
    import torch

    warm = fn()
    del warm
    if cleanup is not None:
        cleanup()
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    result = fn()
    torch.cuda.synchronize(device)
    peak = (torch.cuda.max_memory_allocated(device) - baseline) / MIB
    del result
    gc.collect()
    torch.cuda.empty_cache()
    return peak


def _single_arm(args):
    arm_root = str(Path(args.arm_root).resolve())
    sys.path.insert(0, arm_root)
    import torch

    from gptqmodel.looper.named_module import NamedModule
    from gptqmodel.looper.owq_processor import OWQProcessor
    from gptqmodel.looper.qqq_processor import QQQProcessor
    from gptqmodel.looper.squeezellm_processor import SqueezeLLMProcessor

    device = torch.device(args.device)
    is_cuda = device.type == "cuda"
    records = {}
    cases = []

    def add_case(name, prepare, action, ignore_factory, cleanup=lambda: None):
        cases.append((name, prepare, action, ignore_factory, cleanup))

    def owq_case(name, rows, cols, dtype):
        torch.manual_seed(17)
        linear = torch.nn.Linear(cols, rows, bias=False, dtype=dtype, device=device)
        weight = torch.randn(rows, cols, dtype=dtype, device=device)
        linear.weight.data.copy_(weight)
        replay = torch.randn(rows, cols, dtype=dtype, device=device)
        named = NamedModule(linear, "proj", "model.layers.0.proj", layer_index=0)
        def make_result():
            return SimpleNamespace(
                codes=torch.zeros((rows, cols // 8), dtype=torch.uint8, device=device),
                scales=torch.ones((rows,), dtype=torch.float16, device=device),
                zeros=torch.zeros((rows,), dtype=torch.uint8, device=device),
                weak_indices=torch.zeros((2,), dtype=torch.int32, device=device),
                weak_weight=torch.zeros((rows, 2), dtype=dtype, device=device),
                quantized_weight=replay,
                stats={},
            )

        class _Task:
            nsamples = 1

            def __init__(self, result):
                self.result = result

            def quantize(self):
                return self.result, 0.0, 0.0

            def free(self):
                pass

        def prepare():
            named.state.clear()
            named.weight.data = weight
            processor = object.__new__(OWQProcessor)
            processor.calculate_w_wq_diff = True
            processor.tasks = {"proj": _Task(make_result())}
            processor.lock = threading.RLock()
            processor.draw_progress = lambda *args, **kwargs: None
            processor.record_stat_row = lambda *args, **kwargs: None
            return processor

        def cleanup():
            named.state.clear()
            named.weight.data = weight

        def make_runner():
            state = SimpleNamespace(processor=None)

            def prepared():
                state.processor = prepare()
                return state

            def run():
                state.processor.process(named)
                return named.state["w_wq_diff"]

            return prepared, run

        prepared, run = make_runner()
        add_case(name, prepared, run, lambda: (weight, replay), cleanup)

    def qqq_case(name, rows, cols, dtype):
        torch.manual_seed(23)
        linear = torch.nn.Linear(cols, rows, bias=False, dtype=dtype, device=device)
        weight = torch.randn(rows, cols, dtype=dtype, device=device) * 0.5
        linear.weight.data.copy_(weight)
        wq = torch.randn(rows, cols, dtype=dtype, device=device) * 0.5
        named = NamedModule(linear, "proj", "model.layers.0.proj", layer_index=0)
        result = (
            wq,
            torch.ones((rows,), dtype=torch.float32, device=device),
            torch.zeros((rows,), dtype=torch.int32, device=device),
            torch.arange(cols, dtype=torch.int32, device=device),
            0.0,
            0.0,
            0.0,
            torch.ones((rows,), dtype=torch.float32, device=device),
            1,
        )

        class _Task:
            def quantize(self):
                return result

            def free(self):
                pass

        def prepare():
            named.state.clear()
            named.weight.data = weight
            processor = object.__new__(QQQProcessor)
            processor.calculate_w_wq_diff = True
            processor.tasks = {"proj": _Task()}
            processor.lock = threading.RLock()
            processor.draw_progress = lambda *args, **kwargs: None
            processor.record_stat_row = lambda *args, **kwargs: None
            return processor

        def cleanup():
            named.state.clear()
            named.weight.data = weight

        def make_runner():
            state = SimpleNamespace(processor=None)

            def prepared():
                state.processor = prepare()
                return state

            def run():
                state.processor.process(named)
                return named.state["w_wq_diff"]

            return prepared, run

        prepared, run = make_runner()
        add_case(name, prepared, run, lambda: (weight, wq), cleanup)

    def squeezellm_case(name, rows, cols, dtype, conv1d=False):
        torch.manual_seed(19)
        if conv1d:
            from gptqmodel_torch.conv1d import Conv1D

            wrapped = Conv1D(nf=rows, nx=cols).to(device=device, dtype=dtype)
            weight = torch.randn(cols, rows, dtype=dtype, device=device)
        else:
            wrapped = torch.nn.Linear(cols, rows, bias=False, dtype=dtype, device=device)
            weight = torch.randn(rows, cols, dtype=dtype, device=device)
        wrapped.weight.data.copy_(weight)
        decoded = torch.randn((rows, cols), dtype=torch.float32, device=device)
        named = NamedModule(
            wrapped, "proj", "model.layers.0.self_attn.q_proj", layer_index=0
        )
        named.state["in_features"] = cols
        named.state["out_features"] = rows
        fisher = torch.ones((rows, cols), dtype=torch.float32, device=device)
        def make_result():
            return SimpleNamespace(
                qweight=torch.zeros((cols // 32, rows), dtype=torch.int32, device=device),
                codebook=torch.zeros((rows, 8), dtype=torch.float32, device=device),
                rows=torch.zeros((rows + 1,), dtype=torch.int32, device=device),
                cols=torch.zeros((0,), dtype=torch.int32),
                vals=torch.zeros((0,), dtype=torch.float32),
                quantized_weight=decoded,
                in_features=cols,
                out_features=rows,
                bits=3,
                nnz=0,
                stats={},
            )

        class _Task:
            nsamples = 1

            def __init__(self, *, module, qcfg, fisher):
                self.fisher = fisher
                self.result = make_result()

            def quantize(self):
                return self.result, 0.0, 0.0

            def free(self):
                self.fisher = None

        def prepare():
            named.state.clear()
            named.state["in_features"] = cols
            named.state["out_features"] = rows
            named.state["squeezellm_cfg"] = SimpleNamespace()
            named.weight.data = weight
            processor = object.__new__(SqueezeLLMProcessor)
            processor.calculate_w_wq_diff = True
            processor.squeezellm_fishers = {
                "model.layers.0.self_attn.q_proj": fisher
            }
            processor.task_cls = _Task
            processor.lock = threading.RLock()
            processor.draw_progress = lambda *args, **kwargs: None
            processor.record_stat_row = lambda *args, **kwargs: None
            return processor

        def cleanup():
            named.state.clear()
            named.weight.data = weight

        def make_runner():
            state = SimpleNamespace(processor=None)

            def prepared():
                state.processor = prepare()
                return state

            def run():
                state.processor.process(named)
                return named.state["w_wq_diff"]

            return prepared, run

        prepared, run = make_runner()
        add_case(
            name,
            prepared,
            run,
            lambda: (weight, decoded),
            cleanup,
        )

    def fisher_case(name, rows, cols, dtype):
        torch.manual_seed(29)
        fisher = torch.ones((rows, cols), dtype=dtype, device=device)
        linear = torch.nn.Linear(cols, rows, bias=False, dtype=dtype, device=device)

        def prepare():
            named = NamedModule(linear, "proj", "model.layers.0.proj", layer_index=0)
            processor = object.__new__(SqueezeLLMProcessor)
            processor.squeezellm_fishers = {"model.layers.0.proj": fisher}
            return SimpleNamespace(processor=processor, named=named)

        def make_runner():
            state = SimpleNamespace(holder=None)

            def prepared():
                state.holder = prepare()
                return state

            def run():
                return state.holder.processor._take_fisher(state.holder.named)

            return prepared, run

        prepared, run = make_runner()
        add_case(name, prepared, run, lambda: (fisher,), lambda: None)

    owq_case("owq_diff_2048x2048_fp16", 2048, 2048, torch.float16)
    qqq_case("qqq_diff_2048x2048_bf16", 2048, 2048, torch.bfloat16)
    squeezellm_case(
        "squeezellm_diff_2048x2048_bf16", 2048, 2048, torch.bfloat16, conv1d=False
    )
    squeezellm_case(
        "squeezellm_diff_conv1d_2048x2048_bf16",
        2048,
        2048,
        torch.bfloat16,
        conv1d=True,
    )
    fisher_case("squeezellm_fisher_2048x2048_bt16", 2048, 2048, torch.bfloat16)

    for name, prepare, action, ignore_factory, cleanup in cases:
        def measured():
            prepare()
            return action()

        live = _live_peak_mib(measured, ignore_factory())
        cuda = _cuda_peak_mib(measured, device, cleanup) if is_cuda else None

        for _ in range(2):
            measured()
        latencies = []
        for _ in range(args.iters):
            if is_cuda:
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            result = measured()
            if is_cuda:
                torch.cuda.synchronize(device)
            latencies.append((time.perf_counter() - start) * 1000.0)
            del result
        latency_ms = statistics.median(latencies)
        records[name] = {
            "live_mib": live,
            "cuda_mib": cuda,
            "latency_ms": latency_ms,
        }
        cleanup()
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump({"arm_root": arm_root, "device": str(device), "cases": records}, handle, indent=2)
    else:
        print(json.dumps({"arm_root": arm_root, "device": str(device), "cases": records}, indent=2))
    return 0


def _run_arm(script, arm_root, device, iters):
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as handle:
        out = handle.name
    command = [
        sys.executable,
        str(script),
        "--single",
        "--arm-root",
        str(arm_root),
        "--device",
        str(device),
        "--iters",
        str(iters),
        "--json-out",
        out,
    ]
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    subprocess.run(command, check=True, env=env)
    with open(out, encoding="utf-8") as handle:
        payload = json.load(handle)
    os.unlink(out)
    return payload


def _driver(args):
    candidate_root = Path(__file__).resolve().parents[1]
    baseline_root = Path(args.baseline_root).resolve()
    rounds = []
    for round_index in range(args.rounds):
        order = ("baseline", "candidate") if round_index % 2 == 0 else ("candidate", "baseline")
        result = {}
        for arm in order:
            root = baseline_root if arm == "baseline" else candidate_root
            result[arm] = _run_arm(Path(__file__), root, args.device, args.iters)
        rounds.append(result)

    case_names = sorted(rounds[0]["baseline"]["cases"].keys())
    summary = {}
    for name in case_names:
        row = {}
        for arm in ("baseline", "candidate"):
            live = [round_[arm]["cases"][name]["live_mib"] for round_ in rounds]
            cuda = [round_[arm]["cases"][name]["cuda_mib"] for round_ in rounds]
            latency = [round_[arm]["cases"][name]["latency_ms"] for round_ in rounds]
            row[arm] = {
                "live_mib_median": statistics.median(live),
                "cuda_mib_median": statistics.median([value for value in cuda if value is not None])
                if any(value is not None for value in cuda)
                else None,
                "latency_ms_median": statistics.median(latency),
                "latency_rounds": latency,
            }
        base_lat = row["baseline"]["latency_rounds"]
        cand_lat = row["candidate"]["latency_rounds"]
        base_iqr = (
            statistics.quantiles(base_lat, n=4, method="inclusive")[2]
            - statistics.quantiles(base_lat, n=4, method="inclusive")[0]
        ) / statistics.median(base_lat)
        cand_iqr = (
            statistics.quantiles(cand_lat, n=4, method="inclusive")[2]
            - statistics.quantiles(cand_lat, n=4, method="inclusive")[0]
        ) / statistics.median(cand_lat)
        row["noise_floor"] = max(base_iqr, cand_iqr, 0.03)
        speedup = row["baseline"]["latency_ms_median"] / row["candidate"]["latency_ms_median"]
        row["speedup"] = speedup
        row["verdict"] = "effect" if abs(speedup - 1.0) > row["noise_floor"] else "within noise"
        summary[name] = row

    payload = {"rounds": len(rounds), "summary": summary}
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-root", default="")
    parser.add_argument("--arm-root", default="")
    parser.add_argument("--single", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()
    if args.single:
        if not args.arm_root:
            parser.error("--single requires --arm-root")
        return _single_arm(args)
    if not args.baseline_root:
        parser.error("pass --baseline-root or --single --arm-root")
    return _driver(args)


if __name__ == "__main__":
    raise SystemExit(main())
