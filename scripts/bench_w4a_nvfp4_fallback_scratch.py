#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure bounded W4A NVFP4 portable fallback scratch and latency.

The baseline arms reproduce the pre-change unbounded Torch formulas; the
candidate arms call the shipped bounded fallbacks with ``driver`` disabled so
the same portable path is exercised.  Peak is the ``torch.cuda.max_memory_allocated``
delta above preallocated operands; latency uses the interleaved
``scripts.bench_ab`` protocol.

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_w4a_nvfp4_fallback_scratch.py --rounds 6 --iters 20
"""

from __future__ import annotations

import argparse

import torch

import gptqmodel.nn_modules.qlinear.w4a_nvfp4_cuda as nvfp4_cuda
from scripts.bench_ab import ab


_MIB = 1024 * 1024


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


def _legacy_decode_portable(codes, scales, global_scale, width, output_dtype, padded):
    rows = codes.shape[0]
    local = scales.float().reshape(width // 128, padded // 128, 2, 32, 4, 4)
    local = local.permute(1, 4, 3, 0, 2, 5).reshape(padded, width // 16)[:rows]
    raw = codes.view(torch.uint8)
    values = torch.stack((raw & 15, raw >> 4), dim=-1).reshape(
        rows, width // 16, 16
    )
    magnitude = (((0xC8643210 - 2**32) >> ((values.int() & 7) * 4)) & 15).float()
    decoded = magnitude * torch.where(values < 8, 0.5, -0.5)
    return (
        (decoded * local[..., None] * global_scale)
        .reshape(rows, width)
        .to(output_dtype)
    )


def _legacy_accumulate_portable(
    both, group_scales, global_scale, bias, accumulator, output, first, last, token_scale
):
    rows, doubled = both.shape
    columns = doubled // 2
    total = (both[:, :columns] + 4.0 * both[:, columns:]) * group_scales.float()
    if not first:
        total += accumulator
    if last:
        total *= global_scale
        if token_scale is not None:
            total *= token_scale[:, None]
        if bias is not None:
            total += bias
        output.copy_(total)
    else:
        accumulator.copy_(total)


def _random_operand(rows: int, width: int):
    padded = (rows + 127) // 128 * 128
    codes = torch.randint(
        0, 256, (rows, width // 2), dtype=torch.uint8, device="cuda"
    ).view(torch.float4_e2m1fn_x2)
    scales = torch.randint(
        0, 127, (width // 128, padded * 8), dtype=torch.uint8, device="cuda"
    ).view(torch.float8_e4m3fn)
    return codes, scales


def _decode_case(rows: int, width: int, args: argparse.Namespace) -> None:
    codes, scales = _random_operand(rows, width)
    global_scale = torch.tensor(0.03125, device="cuda")
    original = nvfp4_cuda._decode_portable

    def legacy():
        nvfp4_cuda._decode_portable = _legacy_decode_portable
        return nvfp4_cuda.nvfp4_decode(
            codes, scales, global_scale, width, torch.float32
        )

    def candidate():
        nvfp4_cuda._decode_portable = original
        return nvfp4_cuda.nvfp4_decode(
            codes, scales, global_scale, width, torch.float32
        )

    expected = legacy()
    peak_before = _peak_mib(legacy)
    actual = candidate()
    assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    peak_after = _peak_mib(candidate)
    result = ab(
        legacy,
        candidate,
        rounds=args.rounds,
        iters=args.iters,
        warmup=args.warmup,
        warm_gpu_seconds=0.5,
    )
    nvfp4_cuda._decode_portable = original
    print(
        f"nvfp4_decode rows={rows} width={width}: "
        f"peak {peak_before:.2f} -> {peak_after:.2f} MiB "
        f"median {result.baseline.median:.4f} -> {result.candidate.median:.4f} ms "
        f"speedup {result.speedup:.3f} noise {result.noise_floor:.2f}",
        flush=True,
    )


def _accumulate_case(rows: int, columns: int, args: argparse.Namespace) -> None:
    torch.manual_seed(17)
    both = torch.randn((rows, 2 * columns), device="cuda", dtype=torch.float32)
    group_scales = torch.rand(columns, device="cuda", dtype=torch.float32)
    global_scale = torch.tensor(0.75, device="cuda")
    bias = torch.randn(columns, device="cuda", dtype=torch.float32)
    token_scale = torch.rand(rows, device="cuda", dtype=torch.float32)
    accumulator = torch.empty((rows, columns), device="cuda", dtype=torch.float32)
    output = torch.empty((rows, columns), device="cuda", dtype=torch.bfloat16)
    original = nvfp4_cuda._accumulate_portable

    def legacy():
        nvfp4_cuda._accumulate_portable = _legacy_accumulate_portable
        nvfp4_cuda.nvfp4_accumulate_group(
            both, group_scales, global_scale, bias, accumulator, output,
            first=False, last=True, token_scale=token_scale,
        )

    def candidate():
        nvfp4_cuda._accumulate_portable = original
        nvfp4_cuda.nvfp4_accumulate_group(
            both, group_scales, global_scale, bias, accumulator, output,
            first=False, last=True, token_scale=token_scale,
        )

    legacy()
    legacy_output = output.clone()
    peak_before = _peak_mib(legacy)
    candidate()
    assert torch.equal(output, legacy_output)
    peak_after = _peak_mib(candidate)
    result = ab(
        legacy,
        candidate,
        rounds=args.rounds,
        iters=args.iters,
        warmup=args.warmup,
        warm_gpu_seconds=0.5,
    )
    nvfp4_cuda._accumulate_portable = original
    print(
        f"nvfp4_accumulate rows={rows} columns={columns}: "
        f"peak {peak_before:.2f} -> {peak_after:.2f} MiB "
        f"median {result.baseline.median:.4f} -> {result.candidate.median:.4f} ms "
        f"speedup {result.speedup:.3f} noise {result.noise_floor:.2f}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available() or not hasattr(torch, "float4_e2m1fn_x2"):
        raise RuntimeError("CUDA with native FP4 dtype is required.")

    original_driver = nvfp4_cuda.driver
    nvfp4_cuda.driver = None
    try:
        for rows, width in ((8, 4096), (2048, 4096), (2048, 8192)):
            _decode_case(rows, width, args)
        for rows, columns in ((8, 14336), (2048, 4096), (2048, 14336)):
            _accumulate_case(rows, columns, args)
    finally:
        nvfp4_cuda.driver = original_driver
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
