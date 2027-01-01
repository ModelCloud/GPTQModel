#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A/B peak memory and latency for MACaQ quantizer/processor scratch.

The baseline arm loads the pre-change checkout through ``--arm-root``; the
driver launches the baseline and candidate arms in alternating rounds so both
share GPU clock state without importing two ``gptqmodel`` copies in one
process.  Peak memory reports both the Torch-dispatch live-storage peak and
the CUDA ``max_memory_allocated`` delta above resident inputs; latency is the
median of per-round medians, with the measured round-to-round spread reported
as the noise floor.

Example on an idle GPU::

    CUDA_VISIBLE_DEVICES=1 /root/venv/bin/python \
        scripts/bench_macaq_quant_processor_scratch.py \
        --baseline-root /tmp/macaq_base_c9c6cca --device cuda:0
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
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


def _median_ms(fn, iters, sync):
    samples = []
    for _ in range(iters):
        if sync is not None:
            sync()
        start = time.perf_counter()
        result = fn()
        if sync is not None:
            sync()
        samples.append((time.perf_counter() - start) * 1000.0)
        del result
    return statistics.median(samples)


def _make_processor(result, processor_cls):
    processor = processor_cls.__new__(processor_cls)
    processor.calculate_w_wq_diff = True
    processor.lock = threading.RLock()
    processor.tasks = {"proj": _FakeTask(result)}
    processor.draw_progress = lambda *args, **kwargs: None
    processor._install_packed_replay = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    return processor


class _FakeTask:
    nsamples = 2048
    qcfg = SimpleNamespace(ridge=1.0)

    def __init__(self, result):
        self.result = result

    def quantize(self):
        return self.result, 0.01, 0.02

    def free(self):
        pass


def _single_arm(args):
    arm_root = str(Path(args.arm_root).resolve())
    sys.path.insert(0, arm_root)
    import torch

    from gptqmodel.looper.macaq_processor import MacaqProcessor
    from gptqmodel.looper.named_module import NamedModule
    from gptqmodel.quantization import macaq as macaq_core
    from gptqmodel.quantization.macaq import MacaqQuantResult

    device = torch.device(args.device)
    is_cuda = device.type == "cuda"
    sync = (lambda: torch.cuda.synchronize(device)) if is_cuda else None
    records = {}

    def cpu_fixture(shape, dtype, seed, scale=0.02):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        tensor = (torch.randn(shape, generator=generator) * scale).to(dtype=dtype)
        return tensor.to(device=device)

    def hessian_fixture(rows, cols, seed):
        generator = torch.Generator(device="cpu").manual_seed(seed)
        x = torch.randn(rows, cols, generator=generator).to(device=device)
        h = x.T @ x
        h.diagonal().add_(0.5)
        return h, x

    cases = []

    def add_case(name, prepare, action, ignore_factory, cleanup=lambda: None):
        cases.append((name, prepare, action, ignore_factory, cleanup))

    # 1. D1 balance pre-scale 4096x4096.
    weight_bal = cpu_fixture((4096, 4096), torch.bfloat16, 101)
    x2_bal = torch.rand(4096, generator=torch.Generator().manual_seed(102)).to(device)
    add_case(
        "balance_pre_scale_4096x4096_bf16",
        lambda: None,
        lambda: macaq_core.balance_pre_scale_from_diag(weight_bal, x2_bal, 2048.0, 0.75),
        lambda: (weight_bal, x2_bal),
    )

    def quant_case(name, rows, cols, seed, flip_iters):
        weight = cpu_fixture((rows, cols), torch.bfloat16, seed)
        hessian, _ = hessian_fixture(rows, cols, seed + 1)
        ignore = (weight, hessian)
        add_case(
            name,
            lambda: None,
            lambda: macaq_core.macaq_quantize_weight(
                weight,
                hessian,
                rows,
                n_flip_iters=flip_iters,
                compile_flip=False,
                return_dequantized=True,
            ),
            lambda: ignore,
            lambda: None,
        )

    quant_case("quantize_weight_512x2048_bf16", 512, 2048, 111, 2)
    quant_case("quantize_weight_1024x4096_bf16", 1024, 4096, 121, 2)
    quant_case("quantize_weight_4096x4096_bf16", 4096, 4096, 131, 1)

    def processor_case(name, rows, cols, seed):
        dequant = cpu_fixture((rows, cols), torch.float32, seed, 0.02)
        bh = macaq_core.make_hadamard(32, device=device, dtype=torch.bfloat16)
        pre_scale = (torch.rand(cols, generator=torch.Generator().manual_seed(seed + 2)) + 0.5).to(
            device=device, dtype=torch.bfloat16
        )
        packed = torch.zeros((rows, cols // 2), dtype=torch.uint8, device=device)
        scales = torch.zeros((rows, cols // 32), dtype=torch.uint8, device=device)
        linear = torch.nn.Linear(cols, rows, bias=False, dtype=torch.bfloat16).to(device=device)
        original = cpu_fixture((rows, cols), torch.bfloat16, seed + 3, 0.02)
        with torch.no_grad():
            linear.weight.copy_(original)
        named = NamedModule(linear, "proj", "model.proj", layer_index=0)
        shared = (dequant, bh, pre_scale, packed, scales, original)

        def prepare():
            named.state.clear()
            named.weight.data = original
            result = MacaqQuantResult(
                W_packed=packed,
                W_scales=scales,
                BH=bh,
                in_features=cols,
                out_features=rows,
                pre_scale=pre_scale,
                dequantized_weight=dequant,
            )
            processor = _make_processor(result, MacaqProcessor)
            return processor

        def cleanup():
            named.state.clear()
            named.weight.data = original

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
        add_case(name, prepared, run, lambda: shared, cleanup)

    processor_case("processor_staging_1024x4096_bf16", 1024, 4096, 141)
    processor_case("processor_staging_4096x4096_bf16", 4096, 4096, 151)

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
            if sync is not None:
                sync()
            start = time.perf_counter()
            result = measured()
            if sync is not None:
                sync()
            latencies.append((time.perf_counter() - start) * 1000.0)
            del result
        latency_ms = statistics.median(latencies)
        records[name] = {
            "live_mib": live,
            "cuda_mib": cuda,
            "latency_ms": latency_ms,
        }
        if cleanup is not None:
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
    with __import__("tempfile").NamedTemporaryFile(suffix=".json", delete=False) as handle:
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

    print(json.dumps({"rounds": len(rounds), "summary": summary}, indent=2))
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
