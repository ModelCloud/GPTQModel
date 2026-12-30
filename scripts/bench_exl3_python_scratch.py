#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure EXL3 Python reference-kernel scratch and latency.

Runs the Q4NX/R4NX unpack, decode, pack and R4NX Viterbi helpers, plus the
``ExllamaV3TorchLinear`` small-M decode and large-M prefill forward that
consumes them.  Run the same command on a base checkout and on the change to
fill the before/after table in ``docs/kernel-scratch-lifecycle.md``.

Example (GPU):
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \\
        scripts/bench_exl3_python_scratch.py --device cuda:0 --json out.json

Example (CPU, helpers only):
    PYTHONPATH=. /root/venv/bin/python scripts/bench_exl3_python_scratch.py \\
        --device cpu --dim 1024 --encode-tiles 4 --pack-tiles 1024 --mode functions
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import time
import warnings
from functools import partial

import torch
from torch.profiler import ProfilerActivity, profile

from gptqmodel.exllamav3.q4nx import (
    Q4NX_MULTIPLIER,
    decode_q4nx_states,
    unpack_q4nx_states,
)
from gptqmodel.exllamav3.r4nx import (
    R4NX_MULTIPLIER,
    decode_r4nx_states,
    encode_r4nx_states,
    pack_r4nx_states,
    unpack_r4nx_states,
)
from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear


def _cpu_peak_mib(fn) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with profile(
            activities=[ProfilerActivity.CPU],
            profile_memory=True,
            record_shapes=True,
            with_stack=True,
        ) as prof:
            out = fn()
    del out
    prof.export_memory_timeline("/tmp/exl3_python_scratch_mem.json", device="cpu")
    _, sizes = prof.mem_tl._coalesce_timeline("cpu")
    totals = [sum(row) for row in sizes]
    return (max(totals) - totals[0]) / 2**20


def _cuda_peak_mib(fn) -> float:
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del out
    return (peak - baseline) / 2**20


def _latency_ms(fn, *, repeats: int, cuda: bool) -> float:
    fn()
    if cuda:
        torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        if cuda:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end))
        else:
            start = time.perf_counter()
            fn()
            samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def _measure(name: str, fn, *, repeats: int, cuda: bool, measure_peak: bool) -> dict:
    latency = _latency_ms(fn, repeats=repeats, cuda=cuda)
    peak = None
    if measure_peak:
        if cuda:
            peak = _cuda_peak_mib(fn)
        else:
            peak = _cpu_peak_mib(fn)
    return {"case": name, "peak_mib": peak, "median_ms": round(latency, 4)}


def _module(dim: int, codebook: str, device: torch.device) -> ExllamaV3TorchLinear:
    generator = torch.Generator(device=device).manual_seed(90210)
    if codebook == "q4nx":
        words = 56
        marker = torch.tensor(Q4NX_MULTIPLIER - (1 << 32), dtype=torch.int32, device=device)
    else:
        words = 64
        marker = torch.tensor(R4NX_MULTIPLIER - (1 << 32), dtype=torch.int32, device=device)
    trellis = torch.randint(
        0, 65536, (dim // 16, dim // 16, words), dtype=torch.int32,
        device=device, generator=generator,
    ).to(torch.int16)
    tensors = {
        "trellis": trellis,
        "suh": torch.ones(dim, dtype=torch.float16, device=device),
        "svh": torch.ones(dim, dtype=torch.float16, device=device),
        codebook: marker,
    }
    return ExllamaV3TorchLinear.from_tensors(
        in_features=dim, out_features=dim, name=f"bench_{codebook}", tensors=tensors,
    )


def _forward_rows(args, device: torch.device, cuda: bool, repeats: int) -> list[dict]:
    rows = []
    for codebook in ("q4nx", "r4nx"):
        module = _module(args.forward_dim, codebook, device)
        generator = torch.Generator(device=device).manual_seed(4242)
        for batch in args.rows:
            x = torch.randn(
                batch, args.forward_dim, dtype=torch.float16, device=device, generator=generator
            )
            fn = partial(module, x)
            rows.append(
                _measure(
                    f"forward_{codebook}_M{batch}",
                    fn,
                    repeats=repeats,
                    cuda=cuda,
                    measure_peak=True,
                )
            )
    return rows


def _function_rows(args, device: torch.device, cuda: bool, repeats: int, measure_peak: bool) -> list[dict]:
    rows = []
    kv_q4 = 14
    tiles = args.dim // 16
    packed = torch.randint(
        -32768, 32767, (tiles, tiles, 4 * kv_q4), dtype=torch.int16, device=device
    )
    states = unpack_q4nx_states(packed)
    for name, fn in (
        ("q4nx_unpack", partial(unpack_q4nx_states, packed)),
        ("q4nx_decode", partial(decode_q4nx_states, states)),
        ("r4nx_unpack", partial(unpack_r4nx_states, packed)),
        ("r4nx_decode", partial(decode_r4nx_states, states)),
    ):
        rows.append(_measure(name, fn, repeats=repeats, cuda=cuda, measure_peak=measure_peak))
    del states
    gc.collect()

    fields = torch.randint(
        0, 1 << 16, (args.pack_tiles, 64), dtype=torch.int64, device=device
    )
    rows.append(
        _measure(
            "r4nx_pack",
            partial(pack_r4nx_states, fields, 16),
            repeats=repeats,
            cuda=cuda,
            measure_peak=measure_peak,
        )
    )
    del fields
    gc.collect()

    tiles_r4 = torch.randn(args.encode_tiles, 256, device=device)
    for kv in (10, 12, 14, 16):
        rows.append(
            _measure(
                f"r4nx_encode_kv{kv}",
                partial(encode_r4nx_states, tiles_r4, kv),
                repeats=repeats,
                cuda=cuda,
                measure_peak=measure_peak,
            )
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dim", type=int, default=4096, help="helper square layer width")
    parser.add_argument("--pack-tiles", type=int, default=4096)
    parser.add_argument("--encode-tiles", type=int, default=32)
    parser.add_argument("--forward-dim", type=int, default=1024)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 512])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--mode", choices=("all", "functions", "forward"), default="all")
    parser.add_argument("--label", default="")
    parser.add_argument("--json", default=None)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.set_device(device)
    else:
        # Match the pytest harness on hosts that advertise hundreds of CPUs:
        # the default pool otherwise oversubscribes the shared physical host.
        torch.set_num_threads(
            args.threads if args.threads is not None else min(8, os.cpu_count() or 1)
        )
    rows = []
    if args.mode in ("all", "functions"):
        rows.extend(_function_rows(args, device, cuda, args.repeats, measure_peak=True))
    if args.mode in ("all", "forward"):
        rows.extend(_forward_rows(args, device, cuda, args.repeats))

    label = f" [{args.label}]" if args.label else ""
    print(f"device={device} mode={args.mode} repeats={args.repeats}{label}")
    print(f"{'case':20} {'peak_MiB':10} {'median_ms':12}")
    for row in rows:
        peak = "n/a" if row["peak_mib"] is None else f"{row['peak_mib']:.1f}"
        print(f"{row['case']:20} {peak:10} {row['median_ms']:12.3f}")
    if args.json:
        with open(args.json, "w") as handle:
            json.dump({"device": str(device), "label": args.label, "rows": rows}, handle, indent=2)


if __name__ == "__main__":
    main()
