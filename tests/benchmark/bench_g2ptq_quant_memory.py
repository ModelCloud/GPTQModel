# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Peak transient memory and latency for G2PTQ solver entry points.

CPU peak is the maximum ``Total Allocated`` from the ``torch.profiler``
memory timeline; CUDA peak is ``torch.cuda.max_memory_allocated()`` above the
prepared-input baseline.  Run one scenario per process so profiler and device
state start clean:

    PYTHONPATH=. CUDA_VISIBLE_DEVICES=1 python \
        tests/benchmark/bench_g2ptq_quant_memory.py \
        --device cpu --scenario solver_small --repeats 5 --threads 8
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import time

import torch
import torch.nn as nn
from torch.profiler import profile

from gptqmodel.quantization.config import G2PTQConfig, QuantizeConfig
from gptqmodel.quantization.g2ptq import (
    G2PTQ,
    g2ptq_compensate,
    trust_region_beta,
)


def _solver_inputs(device: torch.device, groups: int, rows_per_group: int, columns: int):
    torch.manual_seed(1)
    module = nn.Linear(columns, groups * rows_per_group, bias=False, device=device)
    qcfg = QuantizeConfig(
        bits=4,
        group_size=64,
        damp_percent=0.01,
        g2ptq=G2PTQConfig(num_groups=groups, alpha_mse=0.01),
        desc_act=False,
        act_group_aware=True,
    )
    task = G2PTQ(module, qcfg=qcfg)
    task.quantizer.configure(perchannel=True)
    basis = torch.randn((groups, columns, columns), device=device) / columns**0.5
    hessian = (
        basis @ basis.transpose(1, 2)
        + 0.5 * torch.eye(columns, device=device)
    ).float()
    gradient = (
        torch.randn((groups * rows_per_group, columns), device=device) * 1e-3
    )
    activations = torch.randn((64, columns), device=device)
    task.add_batch(activations, None)
    task.set_block_statistics(
        group_hessians=hessian,
        weight_gradient=gradient,
        activation_square=torch.ones(columns, device=device),
        trust_alpha=0.01,
    )
    return task


def _solver_case(device, groups, rows_per_group, columns, blocksize):
    def prepare():
        return _solver_inputs(device, groups, rows_per_group, columns)

    def peak_run(task):
        return task.quantize(blocksize=blocksize)

    def timed_run():
        task = _solver_inputs(device, groups, rows_per_group, columns)
        start = time.perf_counter()
        task.quantize(blocksize=blocksize)
        if device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - start

    return prepare, peak_run, timed_run


def _trust_region_case(device):
    groups, rows, columns = 2, 256, 2048
    torch.manual_seed(0)
    weight = torch.randn((groups, rows, columns), device=device)
    gradient = torch.randn((groups, rows, columns), device=device) * 1e-3
    fake = weight.clone()
    factor = torch.randn((groups, columns, columns), device=device) * 1e-2
    factor += (
        torch.eye(columns, device=device).expand(groups, -1, -1) * 0.1
    )

    def run():
        return trust_region_beta(
            weight,
            gradient=gradient,
            fake_quantized=fake,
            alpha=0.01,
            factor=factor,
        )

    def timed_run():
        start = time.perf_counter()
        run()
        if device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - start

    return (lambda: None), (lambda _context: run()), timed_run


def _compensate_case(device):
    groups, rows, columns = 4, 512, 512
    torch.manual_seed(0)
    weight = torch.randn((groups, rows, columns), device=device)
    gradient = torch.randn((groups, rows, columns), device=device) * 1e-3
    beta = torch.rand((groups, rows, 1), device=device)
    factor = torch.randn((groups, columns, columns), device=device) * 1e-2
    factor += (
        torch.eye(columns, device=device).expand(groups, -1, -1) * 0.1
    )

    def run():
        return g2ptq_compensate(
            weight,
            factor,
            gradient,
            beta,
            lambda column: weight[:, :, column],
            blocksize=64,
        )

    def timed_run():
        start = time.perf_counter()
        run()
        if device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter() - start

    return (lambda: None), (lambda _context: run()), timed_run


SCENARIOS = {
    "trust_region_beta": _trust_region_case,
    "compensate": _compensate_case,
    "solver_small": lambda device: _solver_case(device, 4, 64, 512, 128),
    "solver_medium": lambda device: _solver_case(device, 4, 128, 1024, 128),
    "solver_large": lambda device: _solver_case(device, 4, 256, 2048, 128),
}


def _measure_peak(device, prepare, fn):
    context = prepare()
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        fn(context)
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - baseline
    with profile(profile_memory=True, record_shapes=False) as profiler:
        fn(context)
    trace_path = tempfile.mktemp(suffix=".json")
    try:
        profiler.export_chrome_trace(trace_path)
        with open(trace_path, encoding="utf-8") as handle:
            trace = json.load(handle)
    finally:
        os.unlink(trace_path)
    totals = [
        event["args"].get("Total Allocated", 0)
        for event in trace["traceEvents"]
        if event.get("name") == "[memory]"
    ]
    return max(totals, default=0)


def _timed(timed_fn, repeats):
    timed_fn()
    samples = [timed_fn() for _ in range(repeats)]
    return {
        "min_ms": min(samples) * 1000.0,
        "median_ms": statistics.median(samples) * 1000.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--scenario", choices=tuple(SCENARIOS), default="solver_small")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()

    if args.threads is not None:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)

    prepare, peak_run, timed_run = SCENARIOS[args.scenario](device)
    peak = _measure_peak(device, prepare, peak_run)
    timing = _timed(timed_run, args.repeats)
    payload = {
        "device": args.device,
        "scenario": args.scenario,
        "peak_bytes": peak,
        "peak_mib": peak / (1 << 20),
        **timing,
    }
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
