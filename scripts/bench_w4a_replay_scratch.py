#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure W4A replay projection scratch and latency before/after tiling.

The baseline arm is the pre-fix single FP32 GEMM over the whole cast weight.
The candidate arm calls the shipped bounded ``replay_dense_linear``.  Peak is
the ``torch.cuda.max_memory_allocated`` delta above preallocated operands;
latency uses the interleaved ``scripts.bench_ab`` protocol.

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_w4a_replay_scratch.py --rounds 6 --iters 10
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from gptqmodel.nn_modules.qlinear.w4a_llama_replay import replay_dense_linear
from scripts.bench_ab import ab


_MIB = 1024 * 1024


def _legacy(x, weight, bias, output_dtype):
    return F.linear(
        x.float(), weight.float(), bias.float() if bias is not None else None
    ).to(output_dtype)


def _peak_mib(fn, rounds: int = 2) -> float:
    peak = 0.0
    for _ in range(rounds):
        fn()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        output = fn()
        torch.cuda.synchronize()
        peak = max(peak, (torch.cuda.max_memory_allocated() - baseline) / _MIB)
        del output
        torch.cuda.empty_cache()
    return peak


def _case(rows: int, out_features: int, in_features: int, args: argparse.Namespace) -> None:
    generator = torch.Generator(device="cuda").manual_seed(20261231)
    x = torch.randn((rows, in_features), generator=generator, device="cuda", dtype=torch.float32)
    weight = torch.randn(
        (out_features, in_features), generator=generator, device="cuda", dtype=torch.bfloat16
    )
    bias = torch.randn((out_features,), generator=generator, device="cuda", dtype=torch.bfloat16)
    output_dtype = torch.bfloat16

    def legacy():
        return _legacy(x, weight, bias, output_dtype)

    def candidate():
        return replay_dense_linear(x, weight, bias, output_dtype)

    expected = legacy()
    actual = candidate()
    max_diff = (actual.float() - expected.float()).abs().max().item()
    peak_before = _peak_mib(legacy)
    peak_after = _peak_mib(candidate)
    result = ab(
        legacy,
        candidate,
        rounds=args.rounds,
        iters=args.iters,
        warmup=args.warmup,
        warm_gpu_seconds=0.5,
    )
    print(
        f"M={rows} K={in_features} N={out_features}: "
        f"peak {peak_before:.2f} -> {peak_after:.2f} MiB; "
        f"median {result.baseline.median:.4f} -> {result.candidate.median:.4f} ms "
        f"({result.speedup:.2f}x, noise {result.noise_floor * 100:.1f}%, {result.verdict()}); "
        f"max bf16 diff {max_diff:.4f}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for W4A replay measurements.")
    for rows, out_features, in_features in (
        (1, 11008, 4096),   # decode gate/up shape
        (8, 4096, 4096),    # decode attention shape
        (2048, 11008, 4096),  # prefill gate/up shape
        (2048, 4096, 11008),  # prefill down-projection shape
    ):
        _case(rows, out_features, in_features, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
