#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Alternating A/B peak-memory and latency for MixLLM scratch paths.

Each round launches the baseline and candidate workers in opposite order so
thermal and clock drift do not favour one arm.  ``process`` drives
``MixLLMProcessor.process`` with a prebuilt quantizer result to isolate the
FP32 ``w - wq`` plane and replay-weight handoff; the other scenarios exercise
the codec, decode and salience planes.

Usage:
    CUDA_VISIBLE_DEVICES=0 /root/venv/bin/python \
        scripts/bench_mixllmscratch.py \
        --baseline-root /tmp/mixllm-base --rounds 5
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch


SCENARIOS = ("process", "pack", "unpack", "decode", "salience")


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--scenario", choices=SCENARIOS)
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=SCENARIOS,
        default=list(SCENARIOS),
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    return parser.parse_args(argv)


def _make_process_case():
    from gptqmodel import OffloadConfig
    from gptqmodel.looper.mixllm_processor import MixLLMProcessor
    from gptqmodel.looper.named_module import NamedModule
    from gptqmodel.quantization.config import CalibrationConfig, MixLLMConfig

    rows, columns = 4096, 4096
    torch.manual_seed(20261230)
    qcfg = MixLLMConfig(
        bits=4,
        high_bits=8,
        group_size=128,
        high_percent=0,
        use_clip=False,
        offload=OffloadConfig(enabled=False),
    )
    processor = MixLLMProcessor(
        tokenizer=None,
        qcfg=qcfg,
        calibration=CalibrationConfig(),
        calculate_w_wq_diff=True,
    )
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    linear = torch.nn.Linear(columns, rows, bias=False).cuda().half()
    original = linear.weight.data.clone()
    replay = original.clone()
    named = NamedModule(linear, "proj", "model.proj", 0)
    payload = {
        "w4_codes": torch.empty((rows, columns // 2), dtype=torch.uint8),
        "w4_scales": torch.empty((rows, columns // 128), dtype=torch.float16),
        "w4_zeros": torch.empty((rows, columns // 128), dtype=torch.uint8),
        "w8_codes": torch.empty((0, columns), dtype=torch.int8),
        "w8_scales": torch.empty((0, columns // 128), dtype=torch.float16),
        "low_indices": torch.arange(rows, dtype=torch.int32),
        "high_indices": torch.empty((0,), dtype=torch.int32),
    }

    class FakeTask:
        fwd_counter = 0

        def quantize(self):
            return (
                SimpleNamespace(**payload, quantized_weight=replay),
                0.0,
                0.0,
            )

        def free(self):
            pass

    processor.tasks["proj"] = FakeTask()

    def run():
        named.state.clear()
        named.module.weight.data = original
        with torch.inference_mode():
            processor.process(named)
        output = named.state["w_wq_diff"]
        named.state.clear()
        return output

    return run


def _make_pack_case():
    from gptqmodel.quantization.mixllm_codec import pack_w4_codes

    torch.manual_seed(1)
    codes = torch.randint(
        0, 16, (4096, 4096), dtype=torch.uint8, device="cuda"
    )
    return lambda: pack_w4_codes(codes)


def _make_unpack_case():
    from gptqmodel.quantization.mixllm_codec import unpack_w4_codes

    torch.manual_seed(2)
    packed = torch.randint(
        0, 256, (4096, 2048), dtype=torch.uint8, device="cuda"
    )
    return lambda: unpack_w4_codes(packed, 4096, 4096)


def _make_decode_case():
    from gptqmodel.quantization.mixllm_codec import decode_w4_codes

    torch.manual_seed(3)
    rows, columns = 1024, 4096
    codes = torch.randint(
        0, 16, (rows, columns), dtype=torch.uint8, device="cuda"
    )
    zeros = torch.randint(
        0, 16, (rows, columns // 128), dtype=torch.uint8, device="cuda"
    )
    scales = (
        torch.rand((rows, columns // 128), device="cuda") * 0.5 + 0.5
    ).half()
    return lambda: decode_w4_codes(codes, scales, zeros, dtype=torch.float32)


def _make_salience_case():
    from gptqmodel.quantization.mixllm_selection import salience_from_gradients

    torch.manual_seed(4)
    gradients = torch.randn(1, 4096, 4096, dtype=torch.float32, device="cuda")
    deltas = torch.randn(1, 4096, 4096, dtype=torch.float32, device="cuda")
    return lambda: salience_from_gradients({"p": gradients}, {"p": deltas})["p"]


def _make_case(scenario):
    return {
        "process": _make_process_case,
        "pack": _make_pack_case,
        "unpack": _make_unpack_case,
        "decode": _make_decode_case,
        "salience": _make_salience_case,
    }[scenario]()


def _measure(fn, warmup, iters):
    for _ in range(warmup):
        result = fn()
        del result
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del result
    peak_mib = (peak - base) / 2**20

    samples = []
    for _ in range(iters):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1e3)
        del result
    return {
        "peak_mib": round(peak_mib, 3),
        "latency_ms": round(statistics.median(samples), 4),
    }


def _worker(args):
    if args.repo_root is not None:
        sys.path.insert(0, str(Path(args.repo_root).resolve()))
    import gptqmodel

    fn = _make_case(args.scenario)
    result = _measure(fn, args.warmup, args.iters)
    result.update(
        {
            "device": torch.cuda.get_device_name(0),
            "package": gptqmodel.__file__,
        }
    )
    return result


def _run_worker(repo_root, scenario, iters, warmup):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(repo_root).resolve())
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--scenario",
        scenario,
        "--repo-root",
        str(Path(repo_root).resolve()),
        "--iters",
        str(iters),
        "--warmup",
        str(warmup),
    ]
    output = subprocess.run(
        cmd,
        env=env,
        cwd=str(Path(repo_root).resolve()),
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return json.loads(output.strip().splitlines()[-1])


def _run_round(repo_root, scenario, iters, warmup):
    result = _run_worker(repo_root, scenario, iters, warmup)
    return result["peak_mib"], result["latency_ms"]


def main(argv=None):
    args = _parse_args(argv)
    if args.worker:
        print(json.dumps(_worker(args)))
        return 0
    if not torch.cuda.is_available():
        print("CUDA is required for the MixLLM scratch benchmark", file=sys.stderr)
        return 1
    candidate_root = Path(__file__).resolve().parents[1]
    for scenario in args.scenarios:
        candidate_peaks, candidate_times = [], []
        baseline_peaks, baseline_times = [], []
        for round_index in range(args.rounds):
            order = (
                ("baseline", "candidate")
                if round_index % 2 == 0
                else ("candidate", "baseline")
            )
            for arm in order:
                root = args.baseline_root if arm == "baseline" else candidate_root
                if root is None:
                    continue
                peak, latency = _run_round(
                    root, scenario, args.iters, args.warmup
                )
                if arm == "baseline":
                    baseline_peaks.append(peak)
                    baseline_times.append(latency)
                else:
                    candidate_peaks.append(peak)
                    candidate_times.append(latency)
        print(
            f"{scenario}: peak "
            f"{statistics.median(baseline_peaks):.1f} -> "
            f"{statistics.median(candidate_peaks):.1f} MiB, "
            f"median {statistics.median(baseline_times):.3f} -> "
            f"{statistics.median(candidate_times):.3f} ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
