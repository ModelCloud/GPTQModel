#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A/B peak memory and latency for TesseraQ and G2PTQ processor scratch.

The baseline arm loads the pre-change checkout through ``--arm-root``; the
driver launches the baseline and candidate arms in alternating rounds so both
share device clock state without importing two ``gptqmodel`` copies in one
process.  Peak memory reports the Torch-dispatch live-storage peak and, on
CUDA, the ``max_memory_allocated`` delta above resident inputs.  Latency is
the median of per-round medians, with the measured round-to-round spread as
the noise floor.

Example on an idle GPU::

    CUDA_VISIBLE_DEVICES=3 /root/venv/bin/python \
        scripts/bench_tesseraq_g2ptq_processor_scratch.py \
        --baseline-root /tmp/r22_tg_base --device cuda:0
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
import time
import weakref
from pathlib import Path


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


def _cuda_peak_mib(fn, device):
    import torch

    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    result = fn()
    torch.cuda.synchronize(device)
    peak = (torch.cuda.max_memory_allocated(device) - baseline) / MIB
    del result
    torch.cuda.empty_cache()
    return peak


def _single_arm(args):
    arm_root = str(Path(args.arm_root).resolve())
    sys.path.insert(0, arm_root)
    import torch
    import torch.nn as nn

    from gptqmodel.looper.g2ptq_processor import G2PTQProcessor
    from gptqmodel.looper.named_module import NamedModule
    from gptqmodel.looper.tesseraq_processor import (
        TesseraQProcessor,
        _fresh_value,
        _TesseraQLinear,
    )
    from gptqmodel.quantization.config import (
        CalibrationConfig,
        G2PTQConfig,
        OffloadConfig,
        QuantizeConfig,
        TesseraQConfig,
    )
    from gptqmodel.quantization.g2ptq import G2PTQ
    from gptqmodel.quantization.tesseraq import build_grid, initialize_state

    device = torch.device(args.device)
    is_cuda = device.type == "cuda"
    sync = (lambda: torch.cuda.synchronize(device)) if is_cuda else None
    records = {}

    def add_case(name, prepare, run, ignore_factory, cleanup=lambda: None):
        cases.append((name, prepare, run, ignore_factory, cleanup))

    cases = []

    def statistic_cases(dtype, tag):
        rows, columns = 4096, 2048
        generator = torch.Generator(device="cpu").manual_seed(2026)
        activation = (
            torch.randn((rows, columns), generator=generator)
            .to(device=device, dtype=dtype)
        )
        gradient = (
            torch.randn((rows, columns), generator=generator)
            .to(device=device, dtype=dtype)
        )
        rows_view, saliency = G2PTQProcessor._module_rows(activation, gradient)
        shared = (activation, gradient, rows_view, saliency)

        add_case(
            f"g2ptq_module_rows_{tag}",
            lambda: None,
            lambda: G2PTQProcessor._module_rows(activation, gradient),
            lambda: (activation, gradient),
        )

        def activation_square():
            if hasattr(G2PTQProcessor, "_activation_square"):
                return G2PTQProcessor._activation_square(rows_view)
            return rows_view.float().square().sum(dim=0)

        add_case(
            f"g2ptq_activation_square_{tag}",
            lambda: None,
            activation_square,
            lambda: shared,
        )
        add_case(
            f"g2ptq_grouped_hessian_{tag}_g4",
            lambda: None,
            lambda: G2PTQProcessor._accumulate_grouped_hessian(
                None, rows_view, saliency, num_groups=4
            ),
            lambda: shared,
        )

    statistic_cases(torch.float16, "fp16")
    statistic_cases(torch.float32, "fp32")

    def g2ptq_replay_case():
        class ReplayModel:
            support_batch_quantize = False

            def prepare_layer_replay_keep_mask(
                self, *, layer, layer_input, additional_inputs, keep_mask, target_device
            ):
                del layer, layer_input, additional_inputs, target_device
                return keep_mask

            def prepare_layer_replay_kwargs(
                self, *, layer, layer_input, additional_inputs, target_device
            ):
                del layer, layer_input, target_device
                return additional_inputs

        if is_cuda:
            columns, tokens, dtype = 2048, 4096, torch.float16
        else:
            columns, tokens, dtype = 1024, 512, torch.float32
        generator = torch.Generator(device="cpu").manual_seed(77)
        block = nn.Sequential(
            nn.Linear(columns, columns, bias=False),
            nn.GELU(),
            nn.Linear(columns, columns // 2, bias=False),
        ).to(device=device, dtype=dtype)
        with torch.no_grad():
            for linear in (block[0], block[2]):
                linear.weight.copy_(
                    torch.randn(linear.weight.shape, generator=generator)
                    .to(device=device, dtype=dtype)
                )
        inputs = torch.randn((1, tokens, columns), generator=generator).to(
            device=device, dtype=dtype
        )
        with torch.inference_mode():
            targets = block(inputs)
        qcfg = QuantizeConfig(
            bits=4,
            group_size=128,
            g2ptq=G2PTQConfig(num_groups=2),
            offload=OffloadConfig(enabled=False),
        )
        tasks = {
            "0": G2PTQ(block[0], qcfg=qcfg),
            "2": G2PTQ(block[2], qcfg=qcfg),
        }
        state = {
            "layer": block,
            "inputs": [[inputs]],
            "targets": [[targets]],
            "kwargs": [{}],
            "attention_masks": [],
            "position_ids": [],
        }
        processor = G2PTQProcessor(
            tokenizer=None,
            qcfg=qcfg,
            calibration=CalibrationConfig(),
        )
        processor.gptq_model = ReplayModel()
        processor.tasks.update(tasks)
        shared = (block, inputs, targets)

        def run():
            return processor._collect_block_statistics(
                state, None, tasks, use_kl=False, seed=0
            )

        add_case(
            f"g2ptq_block_replay_{'fp16' if is_cuda else 'fp32'}",
            lambda: None,
            run,
            lambda: shared,
        )

    g2ptq_replay_case()

    def tesseraq_cases():
        size = 2048
        generator = torch.Generator(device="cpu").manual_seed(31)
        linear = nn.Linear(size, size, bias=False, device=device, dtype=torch.float16)
        with torch.no_grad():
            linear.weight.copy_(
                torch.randn(linear.weight.shape, generator=generator).to(
                    device=device, dtype=torch.float16
                )
            )
        grid = build_grid(linear.weight.detach(), bits=4, group_size=128)
        state = initialize_state(linear.weight.detach(), grid)
        ignored = (
            linear.weight,
            grid.scale,
            grid.zero,
            grid.g_idx,
            state.nu,
            state.v,
            state.hard_mask,
            state.hard_code,
        )
        add_case(
            "tesseraq_linear_fallback_fp16_2048",
            lambda: None,
            lambda: _TesseraQLinear(
                linear, grid, state, activation="rectified", use_scale_factor=True
            ),
            lambda: ignored,
        )

        half = torch.randn((1, 1024, 4096), device=device, dtype=torch.float16)
        add_case(
            "tesseraq_fresh_value_fp16_1024x4096",
            lambda: None,
            lambda: _fresh_value(half, device, torch.float32),
            lambda: (half,),
        )

        produced = torch.randn((2048, 2048), device=device, dtype=torch.float32)
        target = torch.randn((2048, 2048), device=device, dtype=torch.float32)
        add_case(
            "tesseraq_token_squared_errors_2048",
            lambda: None,
            lambda: TesseraQProcessor._token_squared_errors(produced, target, None),
            lambda: (produced, target),
        )

        processor_size = 2048 if is_cuda else 1024
        processor_dtype = torch.float16 if is_cuda else torch.float32
        batch_count = 4 if is_cuda else 2

        class Block(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(
                    processor_size, processor_size, bias=False,
                    device=device, dtype=processor_dtype,
                )

            def forward(self, hidden):
                return self.proj(hidden)

        torch.manual_seed(11)
        block = Block()
        named = NamedModule(block.proj, "proj", "layers.0.proj", 0)
        batches = [
            torch.randn((1, 4, processor_size), device=device, dtype=processor_dtype)
            for _ in range(batch_count)
        ]
        with torch.inference_mode():
            targets = [[block(batch)] for batch in batches]
        shared = (block.proj.weight, *batches)

        def run_processor():
            processor = TesseraQProcessor(
                tokenizer=None,
                qcfg=TesseraQConfig(
                    bits=4,
                    group_size=128,
                    rounds=1,
                    thresholds=(0.8,),
                    iterations=1,
                    batch_size=4,
                    learning_rate=1e-3,
                    optimize_scale=True,
                    seed=42,
                ),
                calibration=None,
            )
            processor.preprocess(named)
            processor._optimize_layer(
                layer_index=0,
                pristine=block,
                noisy_inputs=[[batch] for batch in batches],
                clean_inputs=[[batch] for batch in batches],
                layer_kwargs=[{} for _ in batches],
                targets=targets,
                layer_module=block,
                position_ids=None,
                attention_masks=None,
            )
            return processor._layer_results["layers.0.proj"]

        add_case(
            f"tesseraq_processor_{processor_size}",
            lambda: None,
            run_processor,
            lambda: shared,
        )

    tesseraq_cases()

    for name, prepare, run, ignore_factory, cleanup in cases:
        def measured():
            prepare()
            return run()

        live = _live_peak_mib(measured, ignore_factory())
        cuda = _cuda_peak_mib(measured, device) if is_cuda else None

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
