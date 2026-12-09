#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Per-layer cost breakdown for the TWLA KOTMS and E2M stages.

Measures the three stages that dominate a TWLA calibration layer:

* ``learn_kotms_rotation`` (the TriGMM Adam shaping pass),
* one guarded E2M score (``e2m_weighted_result`` with ``hinv=None``),
* the final block pass with GPTQ error feedback.

The reported shares are the evidence used to tune ``kotms_iters`` and
``kotms_tol``. The default configuration runs one KOTMS pass, two guard
scores and one final pass per layer; on a calibration-free layer the final
pass reuses the winning guard result.

Example:
    python scripts/benchmark_twla_kotms.py \
        --device cuda:0 --rows 4096 --cols 4096 --kotms-iters 100
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from gptqmodel.quantization.twla import (
    e2m_weighted_result,
    kotms_factorize,
    learn_kotms_rotation,
    twla_block_quantize,
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time(device: torch.device, fn, *, warmup: int, repeat: int) -> float:
    for _ in range(warmup):
        fn()
    _sync(device)
    start = time.perf_counter()
    for _ in range(repeat):
        fn()
    _sync(device)
    return (time.perf_counter() - start) / repeat


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, default=4096)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--e2m-iters", type=int, default=15)
    parser.add_argument("--kotms-iters", type=int, default=100)
    parser.add_argument("--kotms-tol", type=float, default=1e-3)
    parser.add_argument("--kotms-patience", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1, dest="warmup")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0, dest="seed")
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("This benchmark requires a CUDA or ROCm device.")
    torch.manual_seed(args.seed)

    weight = torch.randn(args.rows, args.cols, device=device, dtype=torch.float32) * 0.02
    samples = torch.randn(2048, args.cols, device=device, dtype=torch.float32)
    hessian = samples.mT @ samples
    hinv = torch.linalg.inv(hessian + 0.01 * torch.eye(args.cols, device=device))
    dim_l, dim_r = kotms_factorize(args.cols)

    kotms_seconds = _time(
        device,
        lambda: learn_kotms_rotation(
            weight,
            iters=args.kotms_iters,
            lr=0.01,
            seed=args.seed,
            factors=(dim_l, dim_r),
            tol=args.kotms_tol,
            patience=args.kotms_patience,
        ),
        warmup=args.warmup,
        repeat=args.repeat,
    )
    guard_seconds = _time(
        device,
        lambda: e2m_weighted_result(
            weight,
            hessian,
            group_size=args.group_size,
            blocksize=args.group_size,
            e2m_iters=args.e2m_iters,
        ),
        warmup=args.warmup,
        repeat=args.repeat,
    )
    final_seconds = _time(
        device,
        lambda: twla_block_quantize(
            weight,
            hessian,
            hinv,
            group_size=args.group_size,
            blocksize=args.group_size,
            e2m_iters=args.e2m_iters,
            metadata_dtype=torch.float16,
        ),
        warmup=args.warmup,
        repeat=args.repeat,
    )

    total = kotms_seconds + 2.0 * guard_seconds + final_seconds
    print(f"device: {device} rows={args.rows} cols={args.cols} group={args.group_size}")
    print(f"kotms_iters={args.kotms_iters} kotms_tol={args.kotms_tol} e2m_iters={args.e2m_iters}")
    print(f"learn_kotms_rotation: {kotms_seconds:.3f}s  ({kotms_seconds / total * 100:.1f}%)")
    print(f"guard E2M score:      {guard_seconds:.3f}s  ({guard_seconds / total * 100:.1f}% each)")
    print(f"final block pass:     {final_seconds:.3f}s  ({final_seconds / total * 100:.1f}%)")
    print(f"per-layer total:      {total:.3f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
