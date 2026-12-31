#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure W8A8 block fast-branch scratch and latency.

The baseline arm restores the old whole-plane path by raising the full-plane
budget above any shape; the candidate arm uses the shipped row/column budgets.
Both arms run in one process with alternating order through ``scripts.bench_ab``.

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_fp8_w8a8_block_fast_scratch.py --rounds 5 --iters 10
"""

from __future__ import annotations

import argparse
import functools

import torch

import gptqmodel.nn_modules.qlinear.fp8 as fp8_module
from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
from scripts.bench_ab import ab


_MIB = 1024 * 1024
_DEFAULT_SHAPES = ("4096x4096", "14336x4096")
_DEFAULT_ROWS = (1, 16, 128, 512, 2048, 8192)


def _parse_shape(text: str) -> tuple[int, int]:
    out_text, in_text = text.lower().split("x")
    return int(out_text), int(in_text)


def _make_kernel(out_features: int, in_features: int, seed: int) -> TorchFP8Linear:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    codes = torch.randn(
        (out_features, in_features), generator=generator, device="cuda"
    )
    module = TorchFP8Linear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        format="float8_e4m3fn",
        weight_scale_method="block",
        weight_block_size=(128, 128),
        activation_quant_method="per_token",
        register_buffers=False,
    )
    module.register_buffer("weight", (codes * 0.1).to(torch.float8_e4m3fn))
    module.register_buffer(
        "weight_scale_inv",
        torch.full(
            (out_features // 128, in_features // 128),
            1.0,
            dtype=torch.float32,
            device="cuda",
        ),
    )
    module.register_buffer("bias", None)
    module._invalidate_compiled()
    module = module.to("cuda").eval()
    module._scaled_mm_hard_disabled = True
    return module


def _peak_mib(fn, rounds: int = 2) -> float:
    peak = 0.0
    with torch.inference_mode():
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


def _run_arm(module: TorchFP8Linear, x: torch.Tensor, full_budget: int) -> torch.Tensor:
    fp8_module._FP8_W8A8_BLOCK_FULL_BYTES = full_budget
    with torch.inference_mode():
        return module(x)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shapes", nargs="+", default=list(_DEFAULT_SHAPES))
    parser.add_argument("--rows", nargs="+", type=int, default=list(_DEFAULT_ROWS))
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the FP8 W8A8 block scratch benchmark.")

    original = fp8_module._FP8_W8A8_BLOCK_FULL_BYTES
    baseline_budget = 1 << 60
    candidate_budget = original
    try:
        for shape in args.shapes:
            out_features, in_features = _parse_shape(shape)
            module = _make_kernel(out_features, in_features, seed=args.seed)
            for rows in args.rows:
                generator = torch.Generator(device="cuda").manual_seed(args.seed + rows)
                x = torch.randn(
                    (rows, in_features),
                    generator=generator,
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                baseline = functools.partial(_run_arm, module, x, baseline_budget)
                candidate = functools.partial(_run_arm, module, x, candidate_budget)
                base_out = baseline()
                cand_out = candidate()
                # Row-chunked GEMM may differ from the whole-plane GEMM by at
                # most one activation-dtype rounding step; column-only tiling
                # is bitwise identical (pinned by the regression tests).
                torch.testing.assert_close(cand_out, base_out, rtol=8e-3, atol=8e-3)
                peak_before = _peak_mib(baseline)
                peak_after = _peak_mib(candidate)
                iters = args.iters if rows <= 2048 else max(2, args.iters // 2)
                result = ab(
                    baseline, candidate, rounds=args.rounds, iters=iters, warmup=2
                )
                print(
                    f"{out_features}x{in_features} M={rows} "
                    f"peak {peak_before:.2f} -> {peak_after:.2f} MiB "
                    f"median {result.baseline.median:.4f} -> "
                    f"{result.candidate.median:.4f} ms "
                    f"ratio {result.speedup:.3f} noise {result.noise_floor:.2f} "
                    f"{result.verdict()}",
                    flush=True,
                )
                del x, base_out, cand_out
            del module
            torch.cuda.empty_cache()
    finally:
        fp8_module._FP8_W8A8_BLOCK_FULL_BYTES = original
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
