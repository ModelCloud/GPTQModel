#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure staged GSQ optimizer, hard-weight and snapshot scratch.

The benchmark loads the baseline ``gsq_training`` module from
``--baseline-root`` (a checkout at the base commit) and alternates baseline
and candidate arms in one process for peak device memory and latency.

Run from the candidate checkout:

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_gsq_training_orchestration.py \
        --baseline-root /path/to/base-checkout --device cuda:0
"""

from __future__ import annotations

import argparse
import importlib.util
import statistics
import sys
from pathlib import Path

import torch

from scripts.bench_ab import ab


MIB = 1024 * 1024


def _load_baseline(root: Path):
    path = root / "gptqmodel/quantization/gsq_training.py"
    spec = importlib.util.spec_from_file_location(
        "gptqmodel.quantization._baseline_gsq_training", path,
    )
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "gptqmodel.quantization"
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _peak_once(fn):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
    del result
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return peak


def _peak_pair(base_fn, cand_fn, *, runs=3):
    base, cand = [], []
    for round_index in range(runs):
        if round_index % 2 == 0:
            base.append(_peak_once(base_fn))
            cand.append(_peak_once(cand_fn))
        else:
            cand.append(_peak_once(cand_fn))
            base.append(_peak_once(base_fn))
    return statistics.median(base), statistics.median(cand)


def _training_inputs(rows, columns, group_size, bits, device):
    generator = torch.Generator(device=device).manual_seed(19)
    dense = torch.randn(rows, columns, device=device, dtype=torch.bfloat16, generator=generator) * .02
    scales = (
        dense.abs().view(rows, columns // group_size, group_size).amax(-1).clamp_min(1e-3) / 2.5
    ).float()
    extended = scales.repeat_interleave(group_size, 1)
    levels = (dense.float() / extended).round().clamp(-(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
    weight = (levels * extended).to(torch.bfloat16)
    noise = torch.randn(
        4 if bits == 2 else 5, rows, columns, device=device, dtype=torch.bfloat16,
        generator=generator,
    )
    return weight, scales, noise


def _small_fixture(rows=4, columns=8, group_size=4):
    torch.manual_seed(0)
    dense = torch.randn(rows, columns)
    scales = dense.abs().view(rows, columns // group_size, group_size).amax(-1) / 2 + .1
    extended = scales.repeat_interleave(group_size, 1)
    weight = (dense / extended).round() * extended
    noise = torch.randn(4, rows, columns)
    return weight, scales, noise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline-root", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    base = _load_baseline(Path(args.baseline_root).resolve())
    from gptqmodel.quantization import gsq_training as candidate

    print(
        "stage,shape,peak_base_mib,peak_candidate_mib,latency_base_ms,"
        "latency_candidate_ms,speedup,noise_pct,verdict,digest_equal",
    )

    def report(stage, shape, base_fn, cand_fn, digest_equal, *, iters=None):
        peak_base, peak_cand = _peak_pair(base_fn, cand_fn)
        result = ab(
            base_fn, cand_fn, rounds=args.rounds,
            iters=iters or args.iters, warmup=3,
            warm_gpu_device=device,
        )
        print(
            f"{stage},{shape},{peak_base:.1f},{peak_cand:.1f},"
            f"{result.baseline.median:.4f},{result.candidate.median:.4f},"
            f"{result.speedup:.3f},{result.noise_floor * 100:.1f},{result.verdict()},"
            f"{digest_equal}",
            flush=True,
        )

    rows, columns = 4096, 4096
    torch.manual_seed(31)
    base_parameter = torch.nn.Parameter(torch.randn(rows, columns, device=device))
    cand_parameter = torch.nn.Parameter(base_parameter.detach().clone())
    gradient = torch.randn(rows, columns, device=device)
    base_momentum = torch.randn(rows, columns, device=device)
    cand_momentum = base_momentum.clone()
    base_parameter.grad = gradient
    cand_parameter.grad = gradient
    base_optimizer = base.GSQLion(
        [base_parameter], lr=.01, betas=(.9, .99), weight_decay=.1,
    )
    cand_optimizer = candidate.GSQLion(
        [cand_parameter], lr=.01, betas=(.9, .99), weight_decay=.1,
    )
    base_optimizer.state[base_parameter]["exp_avg"] = base_momentum
    cand_optimizer.state[cand_parameter]["exp_avg"] = cand_momentum
    base_step = base_optimizer.step
    cand_step = cand_optimizer.step
    base_step()
    cand_step()
    lion_equal = (
        torch.equal(base_parameter.detach(), cand_parameter.detach())
        and torch.equal(base_momentum, cand_momentum)
    )
    report("lion_step", f"{rows}x{columns} FP32", base_step, cand_step, lion_equal)
    print(
        f"lion_parity,{rows}x{columns} FP32,{lion_equal},"
        f"{base_parameter.detach().sub(cand_parameter.detach()).abs().max().item():.6g}",
        flush=True,
    )
    del base_parameter, cand_parameter, gradient, base_momentum, cand_momentum
    del base_optimizer, cand_optimizer
    torch.cuda.empty_cache()

    rows, columns, group_size = 4096, 4096, 64
    weight, scales, noise = _training_inputs(rows, columns, group_size, 3, device)
    base_module = base.GSQScalarTrainingModule(
        weight, scales, group_size, bits=3, noise=noise, logits_dtype=torch.float32,
    )
    cand_module = candidate.GSQScalarTrainingModule(
        weight, scales, group_size, bits=3, noise=noise, logits_dtype=torch.float32,
    )
    del weight, scales, noise
    torch.cuda.empty_cache()
    base_hard = base_module.hard_weight
    cand_hard = cand_module.hard_weight
    hard_equal = torch.equal(base_hard(), cand_hard())
    report("hard_weight", f"{rows}x{columns} W3", base_hard, cand_hard, hard_equal)
    print(f"hard_weight_parity,{rows}x{columns} W3,{hard_equal}", flush=True)
    del base_module, cand_module
    torch.cuda.empty_cache()

    weight, scales, noise = _small_fixture()
    weight = weight.to(device)
    scales = scales.to(device)
    noise = noise.to(device)
    base_small = base.GSQScalarTrainingModule(
        weight, scales, 4, bits=2, noise=noise, logits_dtype=torch.float32,
    )
    cand_small = candidate.GSQScalarTrainingModule(
        weight, scales, 4, bits=2, noise=noise, logits_dtype=torch.float32,
    )
    del weight, scales, noise
    storage_shape = (4096, 4096)
    base_small.storage = torch.nn.Parameter(torch.zeros(storage_shape, device=device))
    cand_small.storage = torch.nn.Parameter(torch.zeros(storage_shape, device=device))
    train_target = torch.full((4, 8), 1.0, device=device)
    validation_target = torch.zeros((4, 8), device=device)
    base_logits = base_small.logits.detach().clone()
    base_scales = base_small.scales.detach().clone()
    cand_logits = cand_small.logits.detach().clone()
    cand_scales = cand_small.scales.detach().clone()

    def objective(batch, weights):
        return (weights["weight"] - batch).square().mean()

    def make_fit(module_cls, module, logits, scales):
        def run():
            with torch.no_grad():
                module.logits.copy_(logits)
                module.scales.copy_(scales)
            return module_cls.fit_reconstruction_stage(
                {"weight": module},
                [[(train_target, 32)]],
                objective,
                epochs=2,
                validation_batches=[[(validation_target, 32)]],
                restore_best=True,
                assignment_lr=5e-2,
                scale_lr=5e-2,
                export_weights=False,
            )
        return run

    base_fit = make_fit(base, base_small, base_logits, base_scales)
    cand_fit = make_fit(candidate, cand_small, cand_logits, cand_scales)
    base_result = base_fit()
    cand_result = cand_fit()
    snapshot_equal = (
        base_result["best_validation_epoch"] == cand_result["best_validation_epoch"] == 0
        and base_result["validation_history"] == cand_result["validation_history"]
        and torch.equal(base_small.logits, cand_small.logits)
        and torch.equal(base_small.scales, cand_small.scales)
        and torch.equal(base_small.storage, cand_small.storage)
    )
    report(
        "restore_best_snapshot", f"storage {storage_shape[0]}x{storage_shape[1]}",
        base_fit, cand_fit, snapshot_equal, iters=max(3, args.iters // 4),
    )
    print(f"snapshot_parity,{storage_shape[0]}x{storage_shape[1]},{snapshot_equal}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
