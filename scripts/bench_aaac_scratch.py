#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure AAAC quantization and inference peak memory and latency.

Peak memory is the synchronized ``torch.cuda.max_memory_allocated`` delta around
one call after a warm-up; latency is the median over repeated calls.  Run the
same command on the baseline and candidate trees to compare arms:

    PYTHONPATH=. python scripts/bench_aaac_scratch.py --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn


MIB = 1024**2


def _peak_and_median(device: torch.device, run, *, warmup: int = 2, iters: int = 5):
    for _ in range(warmup):
        out = run()
        del out
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
    else:
        baseline = 0
    timings = []
    peak = baseline
    for _ in range(iters):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = run()
        if device.type == "cuda":
            torch.cuda.synchronize()
            peak = max(peak, torch.cuda.max_memory_allocated())
        timings.append(time.perf_counter() - start)
        del out
    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_bytes = max(0, peak - baseline)
    else:
        peak_bytes = 0
    return peak_bytes / MIB, statistics.median(timings) * 1000.0


def _make_linear(device: torch.device, n: int, k: int, group_size: int, selection_group_size: int, dtype: torch.dtype):
    from gptqmodel.nn_modules.qlinear.aaac import AAACLinear
    from gptqmodel.quantization import FORMAT
    from gptqmodel.quantization import aaac_codec as codec
    from gptqmodel.quantization.aaac import AAACQuantResult
    from gptqmodel.utils.backend import BACKEND

    padded = codec.padded_in_features(k, group_size)
    generator = torch.Generator(device=device).manual_seed(7)
    indices = torch.randint(
        0,
        256,
        (n, padded // 2),
        dtype=torch.uint8,
        device=device,
        generator=generator,
    )
    if group_size == 128:
        scales = torch.zeros((n, padded // group_size, 2), dtype=torch.uint8, device=device)
        scales[..., 0] = 0x00
        scales[..., 1] = 0x3C
    else:
        scales = torch.full((n, padded // group_size, 1), 0x38, dtype=torch.uint8, device=device)
    tables = codec.encode_tables(torch.randn(2, codec.AAAC_TABLE_SIZE, dtype=torch.float32, device=device))
    selection = None
    if selection_group_size < group_size:
        bits = torch.randint(
            0,
            2,
            (n, padded // selection_group_size),
            dtype=torch.bool,
            device=device,
            generator=generator,
        )
        selection = codec.pack_selection(bits)
    result = AAACQuantResult(
        indices=indices,
        scales=scales,
        tables=tables,
        selection=selection,
        quantized_weight=None,
        in_features=k,
        out_features=n,
        bits=4,
        group_size=group_size,
        selection_group_size=selection_group_size,
        scale_type=codec.scale_type_for_group_size(group_size),
        layout_version=codec.AAAC_LAYOUT_VERSION,
    )
    module = AAACLinear(
        bits=4,
        in_features=k,
        out_features=n,
        bias=True,
        group_size=group_size,
        selection_group_size=selection_group_size,
        format=FORMAT.AAAC,
        backend=BACKEND.AAAC_TORCH,
        dtype=dtype,
    ).to(device)
    linear = nn.Linear(k, n, bias=True).to(device=device, dtype=dtype)
    module.pack(linear=linear, aaac_result=result)
    module.post_init()
    return module


def _bench_solver(device: torch.device, iters: int):
    from gptqmodel.quantization.aaac import aaac_solve

    n = 1024
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(n, n, dtype=torch.float32, generator=generator).to(device)
    importance = (torch.rand(n, dtype=torch.float64, generator=generator) + 0.1).to(device)

    def run():
        return aaac_solve(
            weight,
            importance,
            group_size=128,
            selection_group_size=16,
            outer_iters=3,
            inner_iters=10,
        )

    return _peak_and_median(device, run, iters=iters)


def _bench_solver_large(device: torch.device, iters: int):
    from gptqmodel.quantization.aaac import aaac_solve

    n = 4096
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(n, n, dtype=torch.float32, generator=generator).to(device)
    importance = (torch.rand(n, dtype=torch.float64, generator=generator) + 0.1).to(device)

    def run():
        return aaac_solve(
            weight,
            importance,
            group_size=128,
            selection_group_size=16,
            outer_iters=1,
            inner_iters=1,
        )

    return _peak_and_median(device, run, iters=iters)


def _bench_processor(
    device: torch.device,
    calculate_w_wq_diff: bool,
    iters: int,
    *,
    n: int = 2048,
    k: int = 2048,
    dtype: torch.dtype = torch.float16,
):
    import threading

    from gptqmodel.looper.aaac_processor import AAACProcessor
    from gptqmodel.looper.named_module import NamedModule
    from gptqmodel.quantization.aaac import AAAC

    torch.manual_seed(7)
    linear = nn.Linear(k, n, bias=True).to(device=device, dtype=dtype)
    named = NamedModule(linear, "projection", "projection", 0)
    task = AAAC(named)
    task.return_quantized_weight = bool(calculate_w_wq_diff)
    generator = torch.Generator().manual_seed(9)
    inputs = torch.randn(4, k, dtype=torch.float64, generator=generator).to(device)
    task.add_batch(inputs)
    importance = task.importance.detach().clone()
    nsamples = task.nsamples
    processor = AAACProcessor.__new__(AAACProcessor)
    processor.tasks = {"projection": task}
    processor.qcfg = task.qcfg
    processor.calculate_w_wq_diff = calculate_w_wq_diff
    processor.lock = threading.RLock()
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None

    def run():
        task._importance_chunks[device] = importance
        task.nsamples = nsamples
        processor.process(named)
        processor._remove_packed_replay(named)
        named.state.clear()
        return None

    return _peak_and_median(device, run, iters=iters)


def _bench_add_batch(device: torch.device, iters: int):
    from gptqmodel.quantization.aaac import AAAC

    layer = nn.Linear(4096, 4, bias=False).to(device)
    generator = torch.Generator().manual_seed(0)
    inputs = torch.randn(1024, 4096, dtype=torch.float32, generator=generator).to(device)
    row_weights = (torch.rand(1024, dtype=torch.float32, generator=generator) + 0.1).to(device)

    def run():
        task = AAAC(layer)
        task.add_batch(inputs, row_weights=row_weights)
        return task.importance

    return _peak_and_median(device, run, iters=iters)


def _bench_forward(
    device: torch.device, m: int, group_size: int, selection_group_size: int, dtype: torch.dtype, iters: int
):
    n, k = 4096, 4096
    module = _make_linear(device, n, k, group_size, selection_group_size, dtype)
    x = torch.randn(m, k, dtype=dtype, device=device)

    def run():
        with torch.inference_mode():
            return module(x)

    return _peak_and_median(device, run, iters=iters)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--skip-solver", action="store_true")
    parser.add_argument("--skip-solver-large", action="store_true")
    parser.add_argument("--skip-processor", action="store_true")
    parser.add_argument("--skip-add-batch", action="store_true")
    parser.add_argument("--skip-forward", action="store_true")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    results = {}
    if not args.skip_solver:
        results["solver_1024x1024_g128s16_o3i10"] = _bench_solver(device, args.iters)
    if not args.skip_solver_large:
        results["solver_4096x4096_g128s16_o1i1"] = _bench_solver_large(device, args.iters)
    if not args.skip_processor:
        results["processor_2048x2048_fp16"] = _bench_processor(device, False, args.iters)
        results["processor_2048x2048_fp16_eora"] = _bench_processor(device, True, args.iters)
    if not args.skip_add_batch:
        results["add_batch_1024x4096"] = _bench_add_batch(device, args.iters)
    if not args.skip_forward:
        dtype_cases = (
            ("fp16_g128s16", 128, 16, torch.float16),
            ("bf16_g128s16", 128, 16, torch.bfloat16),
            ("fp16_g16s4", 16, 4, torch.float16),
        )
        for label, group_size, selection_group_size, dtype in dtype_cases:
            for m in (1, 16, 2048):
                key = f"forward_{label}_M{m}"
                results[key] = _bench_forward(device, m, group_size, selection_group_size, dtype, args.iters)

    for key, (peak_mib, median_ms) in results.items():
        print(f"{key:38s} peak={peak_mib:8.2f}MiB median={median_ms:9.4f}ms")
    if args.json is not None:
        args.json.write_text(
            json.dumps(
                {key: {"peak_mib": peak, "median_ms": median} for key, (peak, median) in results.items()},
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
