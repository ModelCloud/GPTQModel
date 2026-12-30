#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure FP8 block-scale single-pass decode tiling scratch and latency.

The baseline arm disables the output-column tile selection so the forward takes
the original whole-weight single-pass decode: one full activation-dtype decoded
weight and one full FP32 GEMM product.  The candidate arm keeps the shipped
80 MiB combined panel budget.  Both arms run in one process with alternating
order through ``scripts.bench_ab``.

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_fp8_block_scratch.py --rounds 6 --iters 20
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
_DEFAULT_ROWS = (1, 16, 512, 2048)


def _parse_shape(text: str) -> tuple[int, int]:
    out_text, in_text = text.lower().split("x")
    return int(out_text), int(in_text)


def _make_kernel(out_features: int, in_features: int, seed: int) -> TorchFP8Linear:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    codes = torch.rand(
        (out_features, in_features), generator=generator, device="cuda"
    )
    codes = (codes * 2.0 - 1.0).to(torch.float8_e4m3fn)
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
        register_buffers=False,
    )
    module.register_buffer("weight", codes)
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
    return module.to("cuda").eval()


def _peak_mib(fn, rounds: int) -> float:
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


def _tile_for(module: TorchFP8Linear, rows: int, dtype: torch.dtype) -> int:
    out_features, in_features = module.weight.shape
    return fp8_module._block_decode_tile_columns(
        out_features, in_features, rows, dtype, 128
    )


def _run_arm(module: TorchFP8Linear, x: torch.Tensor, budget: int) -> torch.Tensor:
    fp8_module._FP8_BLOCK_DECODE_SCRATCH_BYTES = budget
    return module(x)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shapes", nargs="+", default=list(_DEFAULT_SHAPES))
    parser.add_argument("--rows", type=int, nargs="+", default=list(_DEFAULT_ROWS))
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the FP8 block scratch benchmark.")

    original = fp8_module._FP8_BLOCK_DECODE_SCRATCH_BYTES
    try:
        for shape in args.shapes:
            out_features, in_features = _parse_shape(shape)
            module = _make_kernel(out_features, in_features, args.seed)
            for rows in args.rows:
                generator = torch.Generator(device="cuda").manual_seed(args.seed + rows)
                x = torch.randn(
                    (rows, in_features),
                    generator=generator,
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                baseline = functools.partial(_run_arm, module, x, 1 << 60)
                candidate = functools.partial(_run_arm, module, x, original)

                with torch.inference_mode():
                    base_out = baseline()
                    cand_out = candidate()
                    max_diff = (base_out.float() - cand_out.float()).abs().max().item()
                    peak_before = _peak_mib(baseline, 2)
                    peak_after = _peak_mib(candidate, 2)
                result = ab(
                    baseline,
                    candidate,
                    rounds=args.rounds,
                    iters=args.iters,
                    warmup=5,
                )
                fp8_module._FP8_BLOCK_DECODE_SCRATCH_BYTES = original
                print(
                    f"{out_features}x{in_features} M={rows} "
                    f"tile={_tile_for(module, rows, x.dtype)} "
                    f"peak {peak_before:.2f} -> {peak_after:.2f} MiB "
                    f"median {result.baseline.median:.4f} -> "
                    f"{result.candidate.median:.4f} ms "
                    f"ratio {result.speedup:.3f} noise {result.noise_floor:.2f} "
                    f"{result.verdict()} maxdiff {max_diff:g}",
                    flush=True,
                )
                del x
            del module
            torch.cuda.empty_cache()
    finally:
        fp8_module._FP8_BLOCK_DECODE_SCRATCH_BYTES = original
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
