#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure bounded FP8 lean Torch-fallback scratch and latency.

The baseline arm forces the pre-fix whole-plane staging (one full
activation-dtype code cast, one full FP32 product and full FP64 restore,
scale and bias planes).  The candidate arm keeps the shipped bounded
staging.  Both arms run in one process through ``scripts.bench_ab``.

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_fp8_lean_fallback_scratch.py --rounds 6 --iters 12
"""

from __future__ import annotations

import argparse
import functools

import torch

import gptqmodel.nn_modules.qlinear.fp8 as fp8_module
from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
from scripts.bench_ab import ab


_MIB = 1024 * 1024
_BIG = 1 << 60
_DEFAULT_SHAPES = ("4096x4096", "11008x4096", "14336x4096", "4096x11008", "4096x14336")
_DEFAULT_ROWS = (1, 16, 512, 2048)
_DEFAULT_DTYPES = ("fp16", "bf16")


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
        weight_scale_method="row",
        register_buffers=False,
    )
    module.register_buffer("weight", codes)
    module.register_buffer(
        "weight_scale_inv",
        torch.full((out_features,), 128.0, dtype=torch.float32, device="cuda"),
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


def _run(
    module: TorchFP8Linear,
    x: torch.Tensor,
    force_full: bool,
    original_full_bytes: int,
) -> torch.Tensor:
    fp8_module._FP8_LEAN_FALLBACK_FULL_BYTES = (
        _BIG if force_full else original_full_bytes
    )
    with torch.inference_mode():
        return module(x)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--shapes", nargs="+", default=list(_DEFAULT_SHAPES))
    parser.add_argument("--rows", type=int, nargs="+", default=list(_DEFAULT_ROWS))
    parser.add_argument(
        "--dtypes", nargs="+", default=list(_DEFAULT_DTYPES), choices=("fp16", "bf16")
    )
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the FP8 lean scratch benchmark.")

    original_supported = fp8_module.fp8_lean_epilogue_supported
    original_full_bytes = fp8_module._FP8_LEAN_FALLBACK_FULL_BYTES
    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16}
    try:
        # The benchmark measures the Torch fallback even where native CUDA
        # kernels are available.
        fp8_module.fp8_lean_epilogue_supported = lambda *_: False
        for dtype_name in args.dtypes:
            dtype = dtype_map[dtype_name]
            for shape in args.shapes:
                out_features, in_features = _parse_shape(shape)
                module = _make_kernel(out_features, in_features, args.seed)
                for rows in args.rows:
                    generator = torch.Generator(device="cuda").manual_seed(
                        args.seed + rows
                    )
                    x = torch.randn(
                        (rows, in_features),
                        generator=generator,
                        device="cuda",
                        dtype=dtype,
                    )

                    baseline = functools.partial(
                        _run, module, x, True, original_full_bytes
                    )
                    candidate = functools.partial(
                        _run, module, x, False, original_full_bytes
                    )
                    with torch.inference_mode():
                        base_out = baseline()
                        cand_out = candidate()
                        max_diff = (
                            (base_out.float() - cand_out.float()).abs().max().item()
                        )
                    peak_before = _peak_mib(baseline, 2)
                    peak_after = _peak_mib(candidate, 2)
                    result = ab(
                        baseline,
                        candidate,
                        rounds=args.rounds,
                        iters=args.iters,
                        warmup=5,
                    )
                    print(
                        f"{dtype_name} {out_features}x{in_features} M={rows} "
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
        fp8_module.fp8_lean_epilogue_supported = original_supported
        fp8_module._FP8_LEAN_FALLBACK_FULL_BYTES = original_full_bytes
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
