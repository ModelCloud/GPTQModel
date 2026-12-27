#!/usr/bin/env python
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Time the NVFP4 GPTQ solver for representative layer shapes.

The solver is launch-bound: a layer has one sequential GPTQ step per input
column, so the wall time is dominated by Python and kernel-launch overhead
rather than arithmetic.  Run this before and after a change to the quantizer
with the same shapes and selector.

Example:

    python scripts/benchmark_nvfp4_quantize.py \
        --shapes 896x896,4864x896,896x4864 --selectors max,schur_replay
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from gptqmodel.quantization.nvfp4 import gptq_nvfp4_quantize


def _make_case(
    out_features: int,
    in_features: int,
    device: torch.device,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=device).manual_seed(seed)
    weight = (
        torch.randn(out_features, in_features, generator=generator, device=device)
        * 0.02
    )
    samples = torch.randn(
        in_features, 2 * in_features, generator=generator, device=device
    )
    hessian = samples @ samples.t() / samples.shape[1]
    hessian.diagonal().add_(0.05)
    return weight, hessian


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time_ms(fn, device: torch.device, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        fn()
    _synchronize(device)
    started = time.perf_counter()
    for _ in range(iterations):
        fn()
    _synchronize(device)
    return (time.perf_counter() - started) * 1000.0 / iterations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shapes",
        default="896x896,4864x896,896x4864",
        help="Comma-separated OUTxIN layer shapes.",
    )
    parser.add_argument("--selectors", default="max,schur_replay")
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device)
    selectors = [item.strip() for item in args.selectors.split(",") if item.strip()]
    print(f"{'shape':>14}  {'selector':<14} {'ms':>10}")

    for shape in args.shapes.split(","):
        out_features, in_features = (int(value) for value in shape.lower().split("x"))
        weight, hessian = _make_case(
            out_features, in_features, device, args.seed
        )
        for selector in selectors:
            result = gptq_nvfp4_quantize(weight, hessian, selector=selector)
            elapsed = _time_ms(
                lambda: gptq_nvfp4_quantize(weight, hessian, selector=selector),
                device,
                args.warmup,
                args.iterations,
            )
            print(
                f"{out_features}x{in_features:<8}  {selector:<14} {elapsed:10.2f}"
                f"  packed_sum={int(result.packed.sum())}"
            )
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
