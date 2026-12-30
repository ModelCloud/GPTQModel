#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure FP64 staging peak and latency for dense rotation weights.

Compares the former full-weight FP64 rotation against the bounded
``_rotate_weight_tiles`` implementation in one process, alternating arm order
every round.

Examples:
    CUDA_VISIBLE_DEVICES=2 /root/venv/bin/python scripts/bench_rotation_scratch.py \
        --device cuda:0
    /root/venv/bin/python scripts/bench_rotation_scratch.py --device cpu
"""

from __future__ import annotations

import argparse
import gc
import statistics
import tempfile
import time
import warnings
from functools import partial
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from gptqmodel.quantization.rotation import hadamard_utils as had
from gptqmodel.quantization.rotation.rotation import _rotate_weight_tiles


def _legacy_rotate(weight, Q, device, *, left):
    work = weight.to(device=device, dtype=torch.float64)
    result = torch.matmul(Q.T, work) if left else torch.matmul(work, Q)
    return result.to(device="cpu", dtype=weight.dtype)


def _legacy_fold(weight, *, online_full_had, online_partial_had, had_K, K, had_dim=-1):
    work_dtype = (
        torch.float32
        if weight.dtype in (torch.float16, torch.bfloat16)
        else weight.dtype
    )
    work = weight.to(work_dtype)

    def apply_transpose(x):
        factor = had_K.T if K != 1 else None
        return had.matmul_hadU_cuda(x, factor, K, portable=x.dtype == torch.float64)

    if online_full_had:
        folded = apply_transpose(work.T.contiguous()).T
    else:
        chunks = work.reshape(-1, had_dim, work.shape[1])
        folded = (
            apply_transpose(chunks.permute(0, 2, 1).contiguous())
            .permute(0, 2, 1)
            .reshape(work.shape)
        )
    return folded.to(weight.dtype)


def _cpu_peak_extra_mb(fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with profile(
            activities=[ProfilerActivity.CPU],
            profile_memory=True,
            record_shapes=True,
            with_stack=True,
        ) as prof:
            out = fn()
        with tempfile.TemporaryDirectory() as tmp:
            prof.export_memory_timeline(str(Path(tmp) / "memory.json"), device="cpu")
        _, sizes = prof.mem_tl._coalesce_timeline("cpu")
    totals = [sum(row) for row in sizes]
    return out, (max(totals) - totals[0]) / 2**20


def _cuda_peak_extra_mb(fn):
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    return out, (peak - baseline) / 2**20


def _latency_ms(fn, device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) * 1000
    del out
    return elapsed


def _peak(fn, device):
    if device.type == "cuda":
        return _cuda_peak_extra_mb(fn)
    return _cpu_peak_extra_mb(fn)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--hidden", type=int)
    parser.add_argument("--intermediate", type=int)
    parser.add_argument("--vocab", type=int)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    if device.type == "cpu":
        hidden = args.hidden or 1024
        intermediate = args.intermediate or 2048
        vocab = args.vocab or 8192
    else:
        hidden = args.hidden or 4096
        intermediate = args.intermediate or 11008
        vocab = args.vocab or 32768

    torch.manual_seed(0)
    Q = torch.randn(hidden, hidden, dtype=torch.float64, device=device)
    shapes = [
        ("embedding", (vocab, hidden), False),
        ("attention_qkv", (hidden, hidden), False),
        ("mlp_input", (intermediate, hidden), False),
        ("mlp_output", (hidden, intermediate), True),
        ("lm_head", (vocab, hidden), False),
    ]
    print(f"device={device} dtype={dtype} hidden={hidden} "
          f"intermediate={intermediate} vocab={vocab} rounds={args.rounds}")
    print("| shape | rows x cols | left | old peak MiB | new peak MiB | old ms | new ms |")
    print("| --- | --- | --- | ---: | ---: | ---: | ---: |")
    for name, shape, left in shapes:
        weight = torch.randn(shape, dtype=torch.float64).to(dtype)
        old = partial(_legacy_rotate, weight, Q, device, left=left)
        new = partial(_rotate_weight_tiles, weight, Q, device, left=left)
        old()
        new()
        _, old_peak = _peak(old, device)
        _, new_peak = _peak(new, device)
        gc.collect()
        old_times, new_times = [], []
        for round_index in range(args.rounds):
            if round_index % 2 == 0:
                old_times.append(_latency_ms(old, device))
                new_times.append(_latency_ms(new, device))
            else:
                new_times.append(_latency_ms(new, device))
                old_times.append(_latency_ms(old, device))
        old_ms = statistics.median(old_times)
        new_ms = statistics.median(new_times)
        print(
            f"| {name} | {shape[0]} x {shape[1]} | {left} | "
            f"{old_peak:.1f} | {new_peak:.1f} | {old_ms:.1f} | {new_ms:.1f} |"
        )
        del weight
        gc.collect()

    print()
    print("| fold shape | old peak MiB | new peak MiB | old ms | new ms |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for shape in [
        (intermediate, hidden),
        (hidden, intermediate),
    ]:
        if not had.hadamard_supported(shape[0]):
            continue
        weight = torch.randn(shape, dtype=torch.float64).to(dtype).to(device)
        had_K, K = had.get_hadK(shape[0])
        if had_K is not None:
            had_K = had_K.to(device)
        old = partial(
            _legacy_fold, weight, online_full_had=True, online_partial_had=False,
            had_K=had_K, K=K,
        )
        new = partial(
            had.fold_online_hadamard_weight, weight, online_full_had=True,
            online_partial_had=False, had_K=had_K, K=K,
        )
        old()
        new()
        _, old_peak = _peak(old, device)
        _, new_peak = _peak(new, device)
        old_times, new_times = [], []
        for round_index in range(args.rounds):
            if round_index % 2 == 0:
                old_times.append(_latency_ms(old, device))
                new_times.append(_latency_ms(new, device))
            else:
                new_times.append(_latency_ms(new, device))
                old_times.append(_latency_ms(old, device))
        print(
            f"| {shape[0]} x {shape[1]} | {old_peak:.1f} | {new_peak:.1f} | "
            f"{statistics.median(old_times):.1f} | {statistics.median(new_times):.1f} |"
        )
        del weight
        gc.collect()


if __name__ == "__main__":
    main()
