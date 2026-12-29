#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure transient scratch and latency of the NVFP4 / MXFP8 Torch decoders.

Run from the repository root:

    python -m scripts.bench_nvfp4_dequant_scratch

The legacy arm is the pre-tiling decoder: it materializes a full int64 code
plane, magnitude and sign planes, a repeated block-scale plane and an expanded
E8M0 factor plane.  Both arms run in one process; latency uses the alternating
protocol from ``scripts/bench_ab.py``.
"""

from __future__ import annotations

import argparse

import torch

from gptqmodel.utils.nvfp4_triton import (
    MXFP8_GROUP,
    NVFP4_GROUP,
    dequant_mxfp8,
    dequant_nvfp4,
)
from scripts.bench_ab import ab


_MIB = 1024 * 1024


def _legacy_nvfp4(packed: torch.Tensor, scales: torch.Tensor, global_scale=1.0) -> torch.Tensor:
    rows, half_k = packed.shape
    k = half_k * 2
    codes = torch.stack([packed & 0xF, packed >> 4], dim=-1).reshape(rows, k).long()
    magnitude = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=packed.device, dtype=torch.float32
    )[codes & 7]
    sign = torch.where((codes & 8) != 0, -1.0, 1.0)
    block = scales.to(torch.float32)[:rows, : k // NVFP4_GROUP]
    value = magnitude * sign * block.repeat_interleave(NVFP4_GROUP, dim=1)
    return value * float(global_scale)


def _legacy_mxfp8(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    rows, k = weight.shape
    byte = scales.view(torch.uint8)[:rows, : k // MXFP8_GROUP].to(torch.float32)
    factor = torch.where(
        byte == 255.0, torch.full_like(byte, float("nan")), torch.exp2(byte - 127.0)
    ).repeat_interleave(MXFP8_GROUP, dim=1)
    return weight.to(torch.float32) * factor


def _peak_bytes(fn) -> int:
    output = fn()
    del output
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    output = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del output
    torch.cuda.empty_cache()
    return peak


def _report(name: str, legacy, candidate, rounds: int, iters: int) -> None:
    before = _peak_bytes(legacy)
    after = _peak_bytes(candidate)
    result = ab(legacy, candidate, rounds=rounds, iters=iters)
    print(
        f"{name}: peak {before / _MIB:.1f} -> {after / _MIB:.1f} MiB, "
        f"median {result.baseline.median:.3f} -> {result.candidate.median:.3f} ms, "
        f"speedup {result.speedup:.2f}x, noise floor {result.noise_floor * 100:.1f}% "
        f"({result.verdict()})"
    )


def _run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required for the peak-allocation measurements")
    torch.manual_seed(7)
    rows, cols = args.rows, args.cols
    device = torch.device("cuda")
    packed = torch.randint(
        0, 256, (rows, cols // 2), device=device, dtype=torch.uint8
    )
    nv_scales = torch.randint(
        0, 127, (rows, cols // NVFP4_GROUP), device=device, dtype=torch.int32
    ).to(torch.uint8).view(torch.float8_e4m3fn)
    weight = torch.randint(
        0, 256, (rows, cols), device=device, dtype=torch.uint8
    ).view(torch.float8_e4m3fn)
    mx_scales = torch.randint(
        119, 135, (rows, cols // MXFP8_GROUP), device=device, dtype=torch.int32
    ).to(torch.uint8)

    _report(
        f"nvfp4 {rows}x{cols}",
        lambda: _legacy_nvfp4(packed, nv_scales, 0.03125),
        lambda: dequant_nvfp4(packed, nv_scales, 0.03125),
        args.rounds,
        args.iters,
    )
    _report(
        f"mxfp8 {rows}x{cols}",
        lambda: _legacy_mxfp8(weight, mx_scales),
        lambda: dequant_mxfp8(weight, mx_scales),
        args.rounds,
        args.iters,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, default=4096)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=10)
    _run(parser.parse_args())


if __name__ == "__main__":
    main()
