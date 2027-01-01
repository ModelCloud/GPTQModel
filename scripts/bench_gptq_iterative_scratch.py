#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure GPTQ fallback and Iterative-GPTQ residual scratch.

Stage cases alternate the legacy full-plane helpers and the production
bounded helpers in one process through ``scripts/bench_ab.py``.  Full cases
alternate two checkouts (the same commit with the change reverted) in
separate worker processes so the real solver entry points are measured
without monkeypatching the lifecycle.

Examples:
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_gptq_iterative_scratch.py --stage-only
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_gptq_iterative_scratch.py \
        --baseline-root /root/gptqmodel-agents/r24/gptq_iterative_base \
        --cases full
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import weakref
from pathlib import Path

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode


WORKER = "--worker" in sys.argv
ROOT = Path.cwd() if WORKER else Path(__file__).resolve().parents[1]
if not WORKER and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if not WORKER:
    from scripts.bench_ab import ab, format_result

from gptqmodel import GPTQConfig, IterativeGPTQConfig, OffloadConfig
from gptqmodel.quantization import gptq_cuda
from gptqmodel.quantization import iterative_gptq as iq
from gptqmodel.quantization.config import FallbackStrategy, QuantizeConfig
from gptqmodel.quantization.gptq import GPTQ


MIB = 1024 * 1024


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of Torch outputs, excluding the given inputs."""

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


def _digest(tensor):
    if tensor is None:
        return "none"
    data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()[:16]


def _payload_digest(parts):
    return hashlib.sha256("|".join(f"{name}:{_digest(value)}" for name, value in parts).encode()).hexdigest()[:16]


def _legacy_fit_scales_eager(codes, previous, gram, weight_gram, midpoint, *, return_system=False):
    rows, groups, size = codes.shape
    target = weight_gram.view(rows, groups, size)
    rhs = weight_gram.new_empty(rows, groups)
    for index in range(groups):
        rhs[:, index] = (codes[:, index].double() * target[:, index]).sum(-1)
    del target
    system = rhs.new_empty(rows, groups, groups)
    for index, block in enumerate(gram.split(size)):
        left = codes[:, index].double()
        projected = (left @ block[:, index * size:]).view_as(codes[:, index:])
        values = projected.mul_(codes[:, index:]).sum(-1)
        system[:, index, index:] = values
        system[:, index:, index] = values
        del projected, left
    dead = system.diagonal(dim1=1, dim2=2) == 0
    system.masked_fill_(dead.unsqueeze(1) | dead.unsqueeze(2), 0)
    system.diagonal(dim1=1, dim2=2).masked_fill_(dead, 1)
    rhs = torch.where(dead, previous.double(), rhs)
    limit = torch.finfo(torch.float16).max / midpoint
    steps, info = torch.linalg.solve_ex(system, rhs.unsqueeze(-1))
    steps = steps.squeeze(-1)
    bad = (info != 0) | ((steps.abs() > limit) | ~torch.isfinite(steps)).any(1)
    for row in bad.nonzero().flatten().tolist():
        steps[row] = iq._bounded_solve(system[row], rhs[row], previous[row], limit).to(steps.device)
    sign = torch.where(steps == 0, previous.double(), steps)
    stored = steps.half().float().abs().clamp_min_(iq.SCALE_STORAGE_FLOOR)
    fit = torch.copysign(stored, sign.float())
    if return_system:
        return fit, system, rhs, dead.any(1)
    return fit


def _legacy_row_loss(weight, gram, codes, scales):
    if isinstance(weight, iq.PackedRows):
        error = weight.read(codes, scales)
    else:
        error = (codes * scales.unsqueeze(-1)).flatten(1).double()
        error.sub_(weight)
    return (error @ gram).mul_(error).sum(1)


def _measure_peak(fn, *, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        result = fn()
        torch.cuda.synchronize(device)
        return torch.cuda.max_memory_allocated(device) - baseline, result
    probe = _LiveBytesProbe()
    with probe:
        result = fn()
    return probe.peak, result


def _peak_calls(fn, *, device, repeats=3):
    peaks = []
    for _ in range(repeats):
        peak, result = _measure_peak(fn, device=device)
        peaks.append(peak)
    return max(peaks), result


def _stage_inputs(rows, cols, device):
    generator = torch.Generator(device=device).manual_seed(3)
    gram = torch.randn(cols, cols, generator=generator, dtype=torch.float64, device=device)
    gram = (gram + gram.T) / 2 + cols * 0.1 * torch.eye(cols, dtype=torch.float64, device=device)
    weight = torch.randn(rows, cols, generator=generator, dtype=torch.float32, device=device)
    codes = torch.randint(-8, 8, (rows, cols // 128, 128), generator=generator, dtype=torch.int8, device=device)
    scales = torch.rand(rows, cols // 128, generator=generator, dtype=torch.float32, device=device) + 0.25
    weight_gram = torch.randn(rows, cols, generator=generator, dtype=torch.float64, device=device)
    previous = torch.ones(rows, cols // 128, dtype=torch.float64, device=device)
    return gram, weight, codes, scales, weight_gram, previous


def _run_stage_cases(args):
    device = torch.device(args.device)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    warm_gpu_seconds = args.warm_gpu_seconds if device.type == "cuda" else 0.0
    warm_gpu_device = device if device.type == "cuda" else None
    sizes = [int(part) for part in args.stage_sizes.split(",") if part]
    for size in sizes:
        rows = cols = size
        gram, weight, codes, scales, weight_gram, previous = _stage_inputs(rows, cols, device)

        legacy_fit = functools.partial(
            _legacy_fit_scales_eager, codes, previous, gram, weight_gram, 8, return_system=True,
        )
        bounded_fit = functools.partial(
            iq._fit_scales, codes, previous, gram, weight_gram, 8, return_system=True,
        )

        original_dot = gptq_cuda.iterative_group_dot_op
        gptq_cuda.iterative_group_dot_op = lambda: None
        try:
            legacy_peak, legacy_result = _peak_calls(legacy_fit, device=device)
            bounded_peak, bounded_result = _peak_calls(bounded_fit, device=device)
            fit_ab = ab(
                legacy_fit, bounded_fit,
                rounds=args.rounds, iters=args.iters, warmup=args.warmup,
                warm_gpu_seconds=warm_gpu_seconds, warm_gpu_device=warm_gpu_device,
                sync=sync,
            )
        finally:
            gptq_cuda.iterative_group_dot_op = original_dot
        assert torch.equal(bounded_result[3], legacy_result[3])
        scale = max(legacy_result[1].abs().max().item(), 1.0)
        assert (bounded_result[1] - legacy_result[1]).abs().max() <= 1e-6 * scale
        assert (bounded_result[0] - legacy_result[0]).abs().max() <= 1e-6 * max(legacy_result[0].abs().max().item(), 1.0)
        print(
            f"fit_eager {size}x{size}: peak {legacy_peak / MIB:7.2f} -> {bounded_peak / MIB:7.2f} MiB  "
            + format_result("latency", fit_ab)
        )

        legacy_loss = functools.partial(_legacy_row_loss, weight, gram, codes, scales)
        bounded_loss = functools.partial(iq._row_loss, weight, gram, codes, scales)

        legacy_peak, legacy_result = _peak_calls(legacy_loss, device=device)
        bounded_peak, bounded_result = _peak_calls(bounded_loss, device=device)
        loss_ab = ab(
            legacy_loss, bounded_loss,
            rounds=args.rounds, iters=args.iters, warmup=args.warmup,
            warm_gpu_seconds=warm_gpu_seconds, warm_gpu_device=warm_gpu_device,
            sync=sync,
        )
        scale = max(legacy_result.abs().max().item(), 1.0)
        assert (bounded_result - legacy_result).abs().max() <= 1e-6 * scale
        print(
            f"row_loss {size}x{size}: peak {legacy_peak / MIB:7.2f} -> {bounded_peak / MIB:7.2f} MiB  "
            + format_result("latency", loss_ab)
        )
        del gram, weight, codes, scales, weight_gram, previous


def _worker_case(args):
    device = torch.device(args.device)
    case = args.case
    if case == "fit_eager":
        rows = cols = args.size
        generator = torch.Generator(device=device).manual_seed(3)
        gram = torch.randn(cols, cols, generator=generator, dtype=torch.float64, device=device)
        gram = (gram + gram.T) / 2 + cols * 0.1 * torch.eye(cols, dtype=torch.float64, device=device)
        codes = torch.randint(-8, 8, (rows, cols // 128, 128), generator=generator, dtype=torch.int8, device=device)
        weight_gram = torch.randn(rows, cols, generator=generator, dtype=torch.float64, device=device)
        previous = torch.ones(rows, cols // 128, dtype=torch.float64, device=device)
        original_dot = gptq_cuda.iterative_group_dot_op
        gptq_cuda.iterative_group_dot_op = lambda: None
        try:
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            baseline = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            fit, system, rhs, dead = iq._fit_scales(
                codes, previous, gram, weight_gram, 8, return_system=True
            )
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter() - started
            peak = torch.cuda.max_memory_allocated(device) - baseline
        finally:
            gptq_cuda.iterative_group_dot_op = original_dot
        digest = _payload_digest([("fit", fit), ("system", system), ("rhs", rhs), ("dead", dead)])
    elif case == "row_loss":
        rows = cols = args.size
        gram, weight, codes, scales, _, _ = _stage_inputs(rows, cols, device)
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        result = iq._row_loss(weight, gram, codes, scales)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated(device) - baseline
        digest = _digest(result)
    elif case == "refine0":
        rows, cols = args.rows, args.cols
        generator = torch.Generator(device=device).manual_seed(5)
        gram = torch.randn(cols, cols, generator=generator, dtype=torch.float64, device=device)
        gram = (gram + gram.T) / 2 + cols * 0.1 * torch.eye(cols, dtype=torch.float64, device=device)
        weight = torch.randn(rows, cols, generator=generator, dtype=torch.float32, device=device)
        steps = torch.ones(rows, cols // 128, device=device)
        cfg = GPTQConfig(
            bits=4, group_size=128, offload=OffloadConfig(enabled=False),
            iterative=IterativeGPTQConfig(),
        )
        object.__setattr__(cfg.iterative, "max_rounds", 0)
        stats = {"tried": [], "accepted": []}
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        output, scales, zeros, loss = iq._refine_rows(
            weight, None, gram, weight, steps, cfg, 128, {}, stats, None,
        )
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated(device) - baseline
        digest = _payload_digest([("output", output), ("scales", scales), ("zeros", zeros), ("loss", loss)])
    elif case == "fallback":
        rows, cols = args.rows, args.cols
        torch.manual_seed(7)
        layer = nn.Linear(cols, rows, bias=False, dtype=torch.float16, device=device)
        with torch.no_grad():
            layer.weight.normal_(0, 0.1)
        qcfg = QuantizeConfig(
            bits=4, group_size=128, sym=True, fallback=None, mse=0,
            offload=OffloadConfig(enabled=False),
        )
        task = GPTQ(layer, qcfg=qcfg)
        task.quantizer.configure(perchannel=True)
        task.nsamples = 0
        weight = layer.weight.detach().float().clone()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        started = time.perf_counter()
        result = task._fallback_quantize(
            FallbackStrategy.RTN, 128, target_device=device, weight=weight,
        )
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated(device) - baseline
        digest = _payload_digest([
            ("q", result[0]), ("scale", result[1]), ("zero", result[2]),
            ("gidx", result[3]), ("loss", torch.tensor(float(result[5].split(":")[-1]))),
        ])
    elif case == "iterative":
        width = args.width
        torch.manual_seed(42)
        layer = nn.Linear(width, width, bias=False, device=device)
        x = torch.randn(2 * width, width, device=device)
        cfg = GPTQConfig(
            bits=4, group_size=128, offload=OffloadConfig(enabled=False),
            iterative=IterativeGPTQConfig(max_rounds=args.max_rounds, mode=args.mode),
        )
        task = iq.IterativeGPTQ(layer, cfg)
        task.quantizer.configure(perchannel=True)
        task.add_batch(x, layer(x))
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        baseline = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        result = task.quantize()
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated(device) - baseline
        task.release_replay_pack()
        digest = _payload_digest([
            ("q", result[0]), ("scale", result[1]), ("zero", result[2]),
            ("gidx", result[3]), ("loss", torch.tensor(float(result[5]))),
        ])
    else:
        raise ValueError(f"unknown case {case}")
    print(json.dumps({
        "case": case, "peak_bytes": int(peak), "elapsed_s": float(elapsed), "digest": digest,
    }))


def _worker_command(script, args, root):
    command = [
        sys.executable, str(script), "--worker",
        "--case", args.case, "--device", str(args.device),
        "--size", str(args.size), "--rows", str(args.rows), "--cols", str(args.cols),
        "--width", str(args.width), "--mode", str(args.mode),
        "--max-rounds", str(args.max_rounds),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root)
    return command, env


def _iqr_ratio(samples):
    ordered = sorted(samples)
    quartiles = statistics.quantiles(ordered, n=4, method="inclusive")
    median = statistics.median(ordered)
    return (quartiles[2] - quartiles[0]) / median if median else 0.0


def _run_full_ab(args):
    if not args.baseline_root:
        print("full: skipped (pass --baseline-root for same-commit subprocess A/B)")
        return
    baseline_root = Path(args.baseline_root).resolve()
    candidate_root = ROOT
    cases = [part for part in args.full_cases.split(",") if part]
    for case in cases:
        if case == "iterative":
            specs = [("iterative", width, 0, 0, "mirror") for width in
                     [int(part) for part in args.iterative_widths.split(",") if part]]
        elif case == "fallback":
            specs = [("fallback", 0, int(part.split("x")[0]), int(part.split("x")[1]), "mirror")
                     for part in args.fallback_shapes.split(",") if part]
        elif case == "refine0":
            specs = [("refine0", 0, int(part.split("x")[0]), int(part.split("x")[1]), "mirror")
                     for part in args.refine_shapes.split(",") if part]
        else:
            raise ValueError(f"unknown full case {case}")
        for name, width, rows, cols, mode in specs:
            args.case = name
            args.width = width
            args.rows = rows
            args.cols = cols
            args.mode = mode
            base_peak, cand_peak, base_time, cand_time = [], [], [], []
            base_digest = cand_digest = None
            for round_index in range(args.rounds):
                order = (
                    ("baseline", "candidate") if round_index % 2 == 0
                    else ("candidate", "baseline")
                )
                for arm in order:
                    root = baseline_root if arm == "baseline" else candidate_root
                    command, env = _worker_command(Path(__file__), args, root)
                    completed = subprocess.run(
                        command, cwd=root, env=env, capture_output=True, text=True, check=True,
                    )
                    line = next(
                        line for line in completed.stdout.splitlines() if line.strip().startswith("{")
                    )
                    record = json.loads(line)
                    if arm == "baseline":
                        base_peak.append(record["peak_bytes"])
                        base_time.append(record["elapsed_s"])
                        base_digest = record["digest"]
                    else:
                        cand_peak.append(record["peak_bytes"])
                        cand_time.append(record["elapsed_s"])
                        cand_digest = record["digest"]
            base_p = max(base_peak) / MIB
            cand_p = max(cand_peak) / MIB
            base_med = statistics.median(base_time) * 1000.0
            cand_med = statistics.median(cand_time) * 1000.0
            noise = max(_iqr_ratio(base_time), _iqr_ratio(cand_time), 0.03)
            speedup = base_med / cand_med if cand_med else 0.0
            shape = f"{width}" if name == "iterative" else f"{rows}x{cols}"
            parity = "match" if base_digest == cand_digest else f"MISMATCH {base_digest} {cand_digest}"
            print(
                f"full {name} {shape} mode={mode}: peak {base_p:8.2f} -> {cand_p:8.2f} MiB  "
                f"median {base_med:8.1f} -> {cand_med:8.1f} ms  speedup {speedup:.3f}x  "
                f"noise {noise * 100:5.1f}%  digest {parity}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--case", default="iterative")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--cols", type=int, default=4096)
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--mode", default="mirror")
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--warm-gpu-seconds", type=float, default=1.0)
    parser.add_argument("--stage-sizes", default="2048,4096")
    parser.add_argument("--cases", default="both")
    parser.add_argument("--full-cases", default="refine0,fallback,iterative")
    parser.add_argument("--baseline-root", default="")
    parser.add_argument("--iterative-widths", default="2048,4096")
    parser.add_argument("--fallback-shapes", default="14336x4096,4096x4096")
    parser.add_argument("--refine-shapes", default="2048x4096")
    args = parser.parse_args()
    if args.worker:
        _worker_case(args)
        return
    if args.cases in ("both", "stage"):
        _run_stage_cases(args)
    if args.cases in ("both", "full"):
        _run_full_ab(args)


if __name__ == "__main__":
    main()
