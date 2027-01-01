#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure FP8 block-scale fallback scratch and latency.

The baseline arm restores the pre-change unbounded staging by raising the
block-decode, block-fallback activation and W8A8 block activation budgets to
``1 << 60``.  The candidate arm keeps the shipped budgets.  Both arms run in
one process with alternating order through ``scripts.bench_ab``.

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_fp8_block_fallback_scratch.py --cases w8a16_autocast w8a8_padded
"""

from __future__ import annotations

import argparse
import functools
import gc
import threading
import time

import torch

import gptqmodel.nn_modules.qlinear.fp8 as fp8_module
from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
from scripts.bench_ab import ab


_MIB = 1024 * 1024
_UNBOUNDED = 1 << 60
_BUDGET_NAMES = (
    "_FP8_BLOCK_DECODE_SCRATCH_BYTES",
    "_FP8_BLOCK_FALLBACK_ACT_BYTES",
    "_FP8_BLOCK_FALLBACK_FULL_BYTES",
    "_FP8_W8A8_BLOCK_ACT_BYTES",
    "_FP8_W8A8_BLOCK_FULL_BYTES",
    "_FP8_W8A8_BLOCK_FULL_FALLBACK_BYTES",
)


def _rss_bytes() -> int:
    with open("/proc/self/status", encoding="ascii") as status:
        for line in status:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("VmRSS missing from /proc/self/status")


def _peak_cpu_mib(fn, rounds: int = 2) -> float:
    peak = 0.0
    for _ in range(rounds):
        gc.collect()
        baseline = _rss_bytes()
        observed = [0]
        stop = threading.Event()

        def sample() -> None:
            while not stop.is_set():
                observed[0] = max(observed[0], _rss_bytes())
                time.sleep(0.001)

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        try:
            output = fn()
            del output
            gc.collect()
        finally:
            stop.set()
            sampler.join(timeout=1)
        peak = max(peak, max(0, observed[0] - baseline) / _MIB)
    return peak


def _peak_cuda_mib(fn, rounds: int = 2) -> float:
    peak = 0.0
    with torch.inference_mode():
        for _ in range(rounds):
            output = fn()
            del output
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


def _make_kernel(
    out_features: int,
    in_features: int,
    *,
    device: str,
    per_token: bool = False,
    block: tuple[int, int] = (128, 128),
    seed: int = 7,
) -> TorchFP8Linear:
    generator = torch.Generator(device=device).manual_seed(seed)
    codes = torch.rand((out_features, in_features), generator=generator, device=device)
    codes = (codes * 2.0 - 1.0) * 0.5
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
        weight_block_size=block,
        activation_quant_method="per_token" if per_token else "none",
        register_buffers=False,
    )
    module.register_buffer("weight", codes.to(torch.float8_e4m3fn))
    block_rows, block_cols = block
    scale = torch.rand(
        (
            (out_features + block_rows - 1) // block_rows,
            (in_features + block_cols - 1) // block_cols,
        ),
        generator=generator,
        device=device,
    )
    scale = (scale + 0.5).to(torch.float32)
    module.register_buffer("weight_scale_inv", scale)
    module.register_buffer("bias", None)
    module._invalidate_compiled()
    module = module.to(device).eval()
    if per_token:
        module._scaled_mm_hard_disabled = True
    module.post_init()
    return module


def _snapshot() -> dict[str, int]:
    return {name: getattr(fp8_module, name) for name in _BUDGET_NAMES}


def _apply(budgets: dict[str, int]) -> None:
    for name, value in budgets.items():
        setattr(fp8_module, name, value)


def _baseline_budgets(case: tuple, original: dict[str, int]) -> dict[str, int]:
    """Budgets that restore the pre-change staging for one scenario."""

    name = case[0]
    budgets = dict(original)
    if "w8a16" in name:
        budgets.update(
            {
                "_FP8_BLOCK_DECODE_SCRATCH_BYTES": _UNBOUNDED,
                "_FP8_BLOCK_FALLBACK_ACT_BYTES": _UNBOUNDED,
                "_FP8_BLOCK_FALLBACK_FULL_BYTES": _UNBOUNDED,
            }
        )
    elif "w8a8" in name:
        budgets.update(
            {
                "_FP8_W8A8_BLOCK_FULL_BYTES": _UNBOUNDED,
                "_FP8_W8A8_BLOCK_FULL_FALLBACK_BYTES": _UNBOUNDED,
            }
        )
    return budgets


def _run_forward(
    module: TorchFP8Linear,
    x: torch.Tensor,
    budgets: dict[str, int],
    *,
    device: str,
    dtype: torch.dtype,
    autocast: bool,
) -> torch.Tensor:
    _apply(budgets)
    with torch.inference_mode():
        if autocast:
            with torch.autocast(device, dtype=dtype):
                return module(x)
        return module(x)


def _scenario(
    name: str,
    out_features: int,
    in_features: int,
    rows: int,
    *,
    device: str,
    dtype: torch.dtype = torch.bfloat16,
    per_token: bool = False,
    autocast: bool = False,
    block: tuple[int, int] = (128, 128),
) -> tuple[str, int, int, int, torch.dtype]:
    return (name, out_features, in_features, rows, device, dtype, per_token, autocast, block)  # type: ignore[return-value]


def _run_case(
    case: tuple,
    *,
    rounds: int,
    iters: int,
) -> None:
    (
        name,
        out_features,
        in_features,
        rows,
        device,
        dtype,
        per_token,
        autocast,
        block,
    ) = case
    module = _make_kernel(
        out_features,
        in_features,
        device=device,
        per_token=per_token,
        block=block,
    )
    generator = torch.Generator(device=device).manual_seed(rows)
    x = torch.randn((rows, in_features), generator=generator, dtype=dtype, device=device)
    original = _snapshot()
    baseline_budgets = _baseline_budgets(case, original)
    candidate_budgets = original

    baseline = functools.partial(
        _run_forward,
        module,
        x,
        baseline_budgets,
        device=device,
        dtype=dtype,
        autocast=autocast,
    )
    candidate = functools.partial(
        _run_forward,
        module,
        x,
        candidate_budgets,
        device=device,
        dtype=dtype,
        autocast=autocast,
    )
    try:
        with torch.inference_mode():
            base_out = baseline()
            cand_out = candidate()
            bitwise = torch.equal(base_out.view(torch.uint8), cand_out.view(torch.uint8))
            max_diff = (base_out.float() - cand_out.float()).abs().max().item()
            if device == "cpu":
                peak_before = _peak_cpu_mib(baseline, 2)
                peak_after = _peak_cpu_mib(candidate, 2)
                result = ab(
                    baseline,
                    candidate,
                    rounds=rounds,
                    iters=iters,
                    warmup=3,
                    warm_gpu_seconds=0,
                    sync=lambda: None,
                )
            else:
                peak_before = _peak_cuda_mib(baseline, 2)
                peak_after = _peak_cuda_mib(candidate, 2)
                result = ab(
                    baseline,
                    candidate,
                    rounds=rounds,
                    iters=iters,
                    warmup=3,
                )
        print(
            f"{name} {out_features}x{in_features} M={rows} "
            f"peak {peak_before:.2f} -> {peak_after:.2f} MiB "
            f"median {result.baseline.median:.4f} -> "
            f"{result.candidate.median:.4f} ms "
            f"ratio {result.speedup:.3f} noise {result.noise_floor:.2f} "
            f"{result.verdict()} bitwise={bitwise} maxdiff={max_diff:.6g}",
            flush=True,
        )
    finally:
        _apply(original)
        del x, module
        if device == "cuda":
            torch.cuda.empty_cache()


def _cases(selected: list[str] | None) -> list[tuple]:
    cases = [
        _scenario(
            "cuda_w8a16_autocast",
            14336,
            4096,
            1,
            device="cuda",
            autocast=True,
        ),
        _scenario(
            "cuda_w8a16_autocast",
            14336,
            4096,
            2048,
            device="cuda",
            autocast=True,
        ),
        _scenario(
            "cuda_w8a16_fp32",
            14336,
            4096,
            1,
            device="cuda",
            dtype=torch.float32,
        ),
        _scenario(
            "cuda_w8a16_padded",
            14335,
            4095,
            1,
            device="cuda",
            block=(128, 128),
        ),
        _scenario(
            "cuda_w8a16_padded",
            14335,
            4095,
            2048,
            device="cuda",
            block=(128, 128),
        ),
        _scenario(
            "cuda_w8a8_padded",
            14335,
            4095,
            2048,
            device="cuda",
            per_token=True,
            block=(128, 128),
        ),
        _scenario(
            "cuda_w8a8_autocast",
            4096,
            4096,
            2048,
            device="cuda",
            per_token=True,
            autocast=True,
        ),
        _scenario(
            "cpu_w8a16",
            14336,
            4096,
            1,
            device="cpu",
        ),
        _scenario(
            "cpu_w8a16",
            4096,
            4096,
            128,
            device="cpu",
        ),
        _scenario(
            "cpu_w8a8",
            8192,
            4096,
            16,
            device="cpu",
            per_token=True,
        ),
        _scenario(
            "cpu_w8a8_prefill",
            4096,
            4096,
            128,
            device="cpu",
            per_token=True,
        ),
    ]
    if selected is None:
        return cases
    return [case for case in cases if case[0] in selected]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=[
            "cuda_w8a16_autocast",
            "cuda_w8a16_fp32",
            "cuda_w8a16_padded",
            "cuda_w8a8_padded",
            "cuda_w8a8_autocast",
            "cpu_w8a16",
            "cpu_w8a8",
            "cpu_w8a8_prefill",
        ],
        default=None,
    )
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=8)
    args = parser.parse_args(argv)

    if torch.cuda.is_available():
        torch.cuda.set_device(0)
    for case in _cases(args.cases):
        rows = case[3]
        iters = args.iters if rows <= 2048 else max(2, args.iters // 2)
        _run_case(case, rounds=args.rounds, iters=iters)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
