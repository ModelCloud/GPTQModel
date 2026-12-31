#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure W8A8 block-scale FP8 per-token epilogue and wide-fallback scratch.

The baseline arm restores the pre-change budgets: an unbounded FP64 per-token
epilogue plane and an unbounded FP64 activation row plane in the wide
fallback.  The candidate arm uses the shipped budgets (24 MiB epilogue row
slice and a 128 MiB wide row budget aligned to 1024 rows).  Both arms keep the
same 64 MiB weight chunk and run in one process with alternating order through
``scripts.bench_ab``.

Usage:
    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_fp8_block_w8a8_scratch.py --rounds 6 --iters 10
"""

from __future__ import annotations

import argparse
import functools

import torch

import gptqmodel.nn_modules.qlinear.fp8 as fp8_module
from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
from scripts.bench_ab import ab


_MIB = 1024 * 1024
_DEFAULT_SHAPES = ("4096x4096", "8192x4096", "4096x14336")
_FAST_ROWS = (1, 16, 128, 2048)
_WIDE_ROWS = (1, 128, 2048)


def _parse_shape(text: str) -> tuple[int, int]:
    out_text, in_text = text.lower().split("x")
    return int(out_text), int(in_text)


def _make_kernel(
    out_features: int, in_features: int, *, wide: bool, seed: int
) -> TorchFP8Linear:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    if wide:
        codes = torch.zeros(
            (out_features, in_features), dtype=torch.float32, device="cuda"
        )
        codes[:, 0] = 0.25
        scale = 2.0**-129
    else:
        codes = (
            torch.rand(
                (out_features, in_features), generator=generator, device="cuda"
            )
            * 2.0
            - 1.0
        )
        scale = 1.0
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
    module.register_buffer("weight", codes.to(torch.float8_e4m3fn))
    module.register_buffer(
        "weight_scale_inv",
        torch.full(
            (out_features // 128, in_features // 128),
            scale,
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


def _run_scenario(
    module: TorchFP8Linear,
    x: torch.Tensor,
    *,
    wide: bool,
    rounds: int,
    iters: int,
) -> tuple[float, float, object]:
    original = (
        fp8_module._FP8_W8A8_BLOCK_SCRATCH_BYTES,
        fp8_module._FP8_W8A8_EPILOGUE_SCRATCH_BYTES,
        fp8_module._FP8_W8A8_WIDE_ROW_BYTES,
    )
    baseline_budgets = (64 * _MIB, 1 << 60, 1 << 60)
    candidate_budgets = original

    def run_with(budgets: tuple[int, int, int]):
        fp8_module._FP8_W8A8_BLOCK_SCRATCH_BYTES = budgets[0]
        fp8_module._FP8_W8A8_EPILOGUE_SCRATCH_BYTES = budgets[1]
        fp8_module._FP8_W8A8_WIDE_ROW_BYTES = budgets[2]
        with torch.inference_mode():
            return module(x)

    baseline = functools.partial(run_with, baseline_budgets)
    candidate = functools.partial(run_with, candidate_budgets)
    try:
        base_out = baseline()
        cand_out = candidate()
        assert torch.equal(
            base_out.view(torch.uint8), cand_out.view(torch.uint8)
        ), "baseline and candidate outputs differ"
        peak_before = _peak_mib(baseline)
        peak_after = _peak_mib(candidate)
        result = ab(baseline, candidate, rounds=rounds, iters=iters, warmup=3)
    finally:
        (
            fp8_module._FP8_W8A8_BLOCK_SCRATCH_BYTES,
            fp8_module._FP8_W8A8_EPILOGUE_SCRATCH_BYTES,
            fp8_module._FP8_W8A8_WIDE_ROW_BYTES,
        ) = original
    return peak_before, peak_after, result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shapes", nargs="+", default=list(_DEFAULT_SHAPES))
    parser.add_argument("--fast-rows", nargs="+", type=int, default=list(_FAST_ROWS))
    parser.add_argument("--wide-rows", nargs="+", type=int, default=list(_WIDE_ROWS))
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the FP8 block W8A8 scratch benchmark.")

    for shape in args.shapes:
        out_features, in_features = _parse_shape(shape)
        for wide, rows_list in ((False, args.fast_rows), (True, args.wide_rows)):
            module = _make_kernel(
                out_features, in_features, wide=wide, seed=args.seed
            )
            for rows in rows_list:
                generator = torch.Generator(device="cuda").manual_seed(
                    args.seed + rows
                )
                if wide:
                    x = torch.ones(
                        (rows, in_features), dtype=torch.bfloat16, device="cuda"
                    )
                else:
                    x = torch.randn(
                        (rows, in_features),
                        generator=generator,
                        dtype=torch.bfloat16,
                        device="cuda",
                    )
                iters = args.iters if rows <= 128 else max(2, args.iters // 2)
                peak_before, peak_after, result = _run_scenario(
                    module, x, wide=wide, rounds=args.rounds, iters=iters
                )
                print(
                    f"{'wide' if wide else 'fast'} {out_features}x{in_features} "
                    f"M={rows} peak {peak_before:.2f} -> {peak_after:.2f} MiB "
                    f"median {result.baseline.median:.4f} -> "
                    f"{result.candidate.median:.4f} ms "
                    f"ratio {result.speedup:.3f} noise {result.noise_floor:.2f} "
                    f"{result.verdict()}",
                    flush=True,
                )
                del x
            del module
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
