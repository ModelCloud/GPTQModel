#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure W4A replay/stream/fallback scratch before and after the bounds.

The baseline arms reproduce the pre-change helpers in this process: a full
FP32 cast before the carrier quantizer, full-plane replay RMSNorm variance and
product, the absolute-value FP8 fallback and the residual add that kept a
separate sum plane beside an owned FP32 reference.
The candidate arms call the shipped helpers.  Peak is the
``torch.cuda.max_memory_allocated`` delta above preallocated operands; latency
uses the alternating protocol in ``scripts/bench_ab.py``.

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_w4a_replay_operand_scratch.py --rounds 6 --iters 20
"""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import torch

from gptqmodel.nn_modules.qlinear.w4a_activation import W4AActivation, pack_activation
from gptqmodel.nn_modules.qlinear.w4a_cuda import _fp8_pack_fallback
from gptqmodel.nn_modules.qlinear.w4a_llama_replay import (
    _dynamic_nvfp4_global_scale,
    _replay_norm,
    round_w4a_activation,
    round_w4a_replay_operand,
)
from gptqmodel.nn_modules.qlinear.w4a_llama_stream import (
    _add_stream,
    _boundary_policy,
    _decode,
    pack_boundary,
)
from scripts.bench_ab import ab, format_result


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


def _bits_equal(left, right):
    if isinstance(left, W4AActivation):
        return (
            isinstance(right, W4AActivation)
            and left.mode == right.mode
            and left.shape == right.shape
            and left.model_dtype == right.model_dtype
            and _bits_equal(left.codes, right.codes)
            and _bits_equal(left.scales, right.scales)
            and (
                (left.reference is None and right.reference is None)
                or (
                    left.reference is not None
                    and right.reference is not None
                    and _bits_equal(left.reference, right.reference)
                )
            )
        )
    if isinstance(left, tuple):
        return (
            isinstance(right, tuple)
            and len(left) == len(right)
            and all(_bits_equal(a, b) for a, b in zip(left, right))
        )
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    return torch.equal(
        left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8)
    )


def _old_round(x, mode, recipe=None, global_scale=None):
    if mode == "w4a_nvfp4" and global_scale is None:
        global_scale = _dynamic_nvfp4_global_scale(x, recipe)
    return round_w4a_activation(x.float(), mode, recipe, global_scale)


def _old_norm(norm, pristine, mode, recipe):
    variance = pristine.float().square().mean(dim=-1, keepdim=True)
    y = pristine.float() * torch.rsqrt(variance + norm.variance_epsilon)
    weight = getattr(norm, "weight", None)
    if weight is not None:
        y.mul_(weight.float())
    return round_w4a_activation(y, mode, recipe)


def _old_fp8_pack_fallback(x):
    xf = x.float()
    scale = xf.abs().amax(-1) / 448.0
    scale = torch.where(scale == 0, 1.0, scale)
    return (xf / scale[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn), scale


def _old_add_stream(left, right, *, owner, boundary):
    left_exact = left.exact(torch.float32)
    right_decoded = _decode(right, torch.float32)
    if right_decoded.dtype in (torch.float16, torch.bfloat16):
        summed = left_exact + right_decoded
    else:
        summed = left_exact + right_decoded.float()
    mode, recipe = _boundary_policy(owner, boundary)
    return pack_boundary(
        owner, boundary, summed, mode, model_dtype=left.model_dtype, recipe=recipe,
        reference=summed,
    )


def _report(name: str, legacy, candidate, args: argparse.Namespace) -> None:
    expected = legacy()
    actual = candidate()
    if not _bits_equal(expected, actual):
        raise AssertionError(f"{name}: candidate output differs from baseline")
    del expected, actual
    before = _peak_mib(legacy)
    after = _peak_mib(candidate)
    result = ab(
        legacy,
        candidate,
        rounds=args.rounds,
        iters=args.iters,
        warmup=args.warmup,
        warm_gpu_seconds=1.5,
    )
    print(
        f"{name:44s} peak {before:7.2f} -> {after:7.2f} MiB  "
        f"{result.baseline.median:.4f} -> {result.candidate.median:.4f} ms  "
        f"{format_result('', result).strip()}",
        flush=True,
    )


def _round_cases(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(20261231)
    for rows in (8, 2048):
        width = 4096
        x = torch.randn(
            (rows, width), generator=generator, device=device, dtype=torch.bfloat16
        )
        for mode, recipe in (
            ("w4afp8", None),
            ("w4a_nvfp4", "nvidia"),
            ("w4a_nvfp4", "least_squares"),
        ):
            label = f"round {mode}/{recipe or '-'} {rows}x{width}"
            _report(
                label,
                lambda x=x, mode=mode, recipe=recipe: _old_round(x, mode, recipe),
                lambda x=x, mode=mode, recipe=recipe: round_w4a_replay_operand(
                    x, mode, recipe
                ),
                args,
            )


def _norm_cases(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(20261232)
    for rows in (8, 2048):
        width = 4096
        pristine = torch.randn(
            (rows, width), generator=generator, device=device, dtype=torch.bfloat16
        )
        norm = SimpleNamespace(
            variance_epsilon=1e-5,
            weight=torch.randn(
                width, generator=generator, device=device, dtype=torch.bfloat16
            ),
        )
        for mode, recipe in (
            ("w4afp8", None),
            ("w4a_nvfp4", "nvidia"),
            ("w4a_nvfp4", "least_squares"),
        ):
            label = f"replay_norm {mode}/{recipe or '-'} {rows}x{width}"
            _report(
                label,
                lambda n=norm, p=pristine, m=mode, r=recipe: _old_norm(n, p, m, r),
                lambda n=norm, p=pristine, m=mode, r=recipe: _replay_norm(
                    n, p, p, m, r, preserve_codes=False
                ),
                args,
            )


def _fallback_cases(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(20261233)
    for rows in (8, 2048):
        width = 4096
        x = torch.randn(
            (rows, width), generator=generator, device=device, dtype=torch.bfloat16
        )
        _report(
            f"fp8_pack_fallback {rows}x{width}",
            lambda x=x: _old_fp8_pack_fallback(x),
            lambda x=x: _fp8_pack_fallback(x),
            args,
        )


def _add_stream_cases(args: argparse.Namespace) -> None:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(20261234)
    owner = SimpleNamespace(_w4a_output_mode="w4afp8", _w4a_output_recipe=None)
    for rows in (8, 2048):
        width = 4096
        reference = torch.randn(
            (rows, width), generator=generator, device=device, dtype=torch.bfloat16
        )
        left = pack_activation(
            torch.randn((rows, width), generator=generator, device=device, dtype=torch.bfloat16),
            "w4afp8",
            reference=reference,
        )
        right = torch.randn(
            (rows, width), generator=generator, device=device, dtype=torch.bfloat16
        )
        _report(
            f"add_stream bf16-reference {rows}x{width}",
            lambda: _old_add_stream(left, right, owner=owner, boundary="output"),
            lambda: _add_stream(left, right, owner=owner, boundary="output"),
            args,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for W4A replay measurements.")
    _round_cases(args)
    _norm_cases(args)
    _fallback_cases(args)
    _add_stream_cases(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
