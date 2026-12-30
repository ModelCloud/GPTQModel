#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure MACaQ Triton W4A16 weight and W4A4 fallback scratch before/after.

The baseline arm reproduces the pre-tiling algorithms in this process, so both
arms share one allocator, GPU clock and runtime. Peak memory is the delta of
``torch.cuda.max_memory_allocated`` around one call after a warm-up; latency
uses the alternating protocol in ``scripts/bench_ab.py``.

Run on an idle GPU:

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_macaq_triton_scratch.py --device cuda:0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


try:
    from scripts.bench_ab import ab, format_result, self_check
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result, self_check

from gptqmodel.quantization import macaq as macaq_core
from gptqmodel.utils import macaq_triton
from gptqmodel.utils.macaq_triton import mxfp4_w4a4_linear, mxfp4_w4a16_linear


MIB = 1024**2


def _old_transformed(x, pre_scale, bh, *, rounding="reference"):
    """Pre-tiling W4A4 fallback from ``_quantize_transformed_mxfp4``."""

    rows, k = x.shape
    if rows == 0:
        return (
            torch.empty(0, k // 2, dtype=torch.uint8, device=x.device),
            torch.empty(0, k // 32, dtype=torch.uint8, device=x.device),
        )
    scale = pre_scale.float() if pre_scale is not None else None
    bh_work = bh.float() if bh is not None else None
    if scale is not None and x.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        work = x * scale
    elif scale is not None:
        work = x.to(torch.float32) * scale
    else:
        work = x.to(torch.float32)
    if bh_work is not None:
        if scale is None and work is x:
            work = x.to(torch.bfloat16).to(torch.float32)
        else:
            rounded = work.to(torch.bfloat16)
            work.copy_(rounded)
            del rounded
        rotated = macaq_triton.rotate_blocks(work, bh_work)
        del work
        work = rotated
    packed = torch.empty(rows, k // 2, dtype=torch.uint8, device=x.device)
    e8m0 = torch.empty(rows, k // 32, dtype=torch.uint8, device=x.device)
    macaq_triton._quantize_mxfp4_rows(work, packed, e8m0, rounding=rounding, round_bf16=True)
    return packed, e8m0


def _old_w4a16(x, w_packed, w_scales, bias):
    weight = macaq_triton.dequant_w4_to_bf16(w_packed, w_scales)
    return macaq_triton.linear_fp32_reduce(x, weight, bias)


def _old_w4a4_fallback(x, w_packed, w_scales, pre_scale, bh):
    """Run the pre-tiling packer through the unchanged W4A4 GEMM."""

    rows, k = x.shape
    n = w_packed.shape[0]
    a_packed, a_scales = _old_transformed(x, pre_scale, bh)
    block_m, block_n, block_k, warps, stages = macaq_triton._pick_tiles(rows, k)
    block_k = max(int(block_k), 64)
    while block_k > 64 and (block_k > k or k % block_k):
        block_k //= 2
    block_k = max(block_k, 64)
    out = torch.empty(rows, n, dtype=x.dtype, device=x.device)
    grid = (
        macaq_triton.triton.cdiv(rows, block_m),
        macaq_triton.triton.cdiv(n, block_n),
    )
    w_scales_bytes = w_scales.view(torch.uint8)
    with macaq_triton._launch_device(x.device):
        macaq_triton._dense_mx_gemm_kernel[grid](
            a_packed,
            w_packed,
            a_scales,
            w_scales_bytes,
            out,
            w_scales_bytes,
            rows,
            n,
            k,
            a_packed.stride(0),
            w_packed.stride(0),
            a_scales.stride(0),
            w_scales_bytes.stride(0),
            out.stride(0),
            OUT_SCALE=1.0,
            HAS_BIAS=False,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            num_warps=warps,
            num_stages=stages,
        )
    return out


def _peak_delta(fn):
    fn()  # warm kernels and allocator
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline


def _measure(label, old_fn, new_fn, *, rounds, iters, warmup):
    old_peak = _peak_delta(old_fn)
    new_peak = _peak_delta(new_fn)
    result = ab(
        old_fn,
        new_fn,
        rounds=rounds,
        iters=iters,
        warmup=warmup,
        warm_gpu_seconds=0.4,
    )
    print(
        f"{label}: peak old={old_peak / MIB:.2f} MiB new={new_peak / MIB:.2f} MiB | {format_result('latency', result)}"
    )


def _make_weights(device, out_features, in_features, seed=20261229):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    packed = torch.randint(
        0,
        256,
        (out_features, in_features // 2),
        dtype=torch.uint8,
        generator=generator,
    ).to(device)
    scales = torch.full((out_features, in_features // 32), 122, dtype=torch.uint8, device=device)
    return packed, scales


def _run_w4a16(device, rows, in_features, out_features, *, rounds, iters, warmup):
    dtype = torch.bfloat16
    x = torch.randn(rows, in_features, device=device, dtype=dtype)
    bias = torch.randn(out_features, device=device, dtype=dtype) * 0.1
    w_packed, w_scales = _make_weights(device, out_features, in_features)
    with torch.inference_mode():
        _measure(
            f"W4A16 BF16 rows={rows} K={in_features} N={out_features}",
            lambda: _old_w4a16(x, w_packed, w_scales, bias),
            lambda: mxfp4_w4a16_linear(x, w_packed, w_scales, bias=bias, compute_dtype=dtype),
            rounds=rounds,
            iters=iters,
            warmup=warmup,
        )


def _run_w4a4_fallback(
    device,
    rows,
    in_features,
    out_features,
    *,
    rotation,
    rounds,
    iters,
    warmup,
):
    dtype = torch.bfloat16
    x = torch.randn(rows, in_features, device=device, dtype=dtype)
    pre_scale = torch.rand(in_features, device=device, dtype=dtype) + 0.5
    bh = macaq_core.make_hadamard(rotation, device=device, dtype=dtype) if rotation else None
    w_packed, w_scales = _make_weights(device, out_features, in_features)
    name = f"bh={rotation}" if bh is not None else "pre_scale-only"
    with torch.inference_mode():
        _measure(
            f"W4A4 {name} BF16 rows={rows} K={in_features} N={out_features}",
            lambda: _old_w4a4_fallback(x, w_packed, w_scales, pre_scale, bh),
            lambda: mxfp4_w4a4_linear(x, w_packed, w_scales, pre_scale=pre_scale, bh=bh),
            rounds=rounds,
            iters=iters,
            warmup=warmup,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=15)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--self-check-only", action="store_true")
    parser.add_argument("--allow-noisy", action="store_true")
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        parser.error("CUDA is required for MACaQ Triton scratch measurement")
    torch.cuda.set_device(torch.device(args.device))
    print(f"device={torch.cuda.get_device_name(torch.cuda.current_device())} torch={torch.__version__}")

    def self_check_work():
        a = torch.randn(1024, 1024, dtype=torch.float16, device=args.device)
        b = torch.randn(1024, 1024, dtype=torch.float16, device=args.device)
        return lambda: torch.mm(a, b)

    check = self_check(
        self_check_work(),
        rounds=max(6, args.rounds),
        iters=max(20, args.iters),
        warm_gpu_seconds=0.5,
    )
    print(format_result("A/A self-check", check))
    if check.is_effect and not args.allow_noisy:
        print("A/A self-check exceeded its noise floor; rerun on an idle GPU.")
        return 1
    if args.self_check_only:
        return 0

    for rows in (1, 16):
        _run_w4a16(
            args.device,
            rows,
            4096,
            4096,
            rounds=args.rounds,
            iters=args.iters,
            warmup=args.warmup,
        )
    for rows in (2048, 4096):
        _run_w4a16(
            args.device,
            rows,
            4096,
            4096,
            rounds=args.rounds,
            iters=args.iters,
            warmup=args.warmup,
        )
    _run_w4a16(
        args.device,
        2048,
        4096,
        3072,
        rounds=args.rounds,
        iters=args.iters,
        warmup=args.warmup,
    )
    for rows in (1, 16, 2048):
        _run_w4a4_fallback(
            args.device,
            rows,
            4096,
            2048,
            rotation=0,
            rounds=args.rounds,
            iters=args.iters,
            warmup=args.warmup,
        )
    for rows in (2048, 4096):
        _run_w4a4_fallback(
            args.device,
            rows,
            4096,
            2048,
            rotation=64,
            rounds=args.rounds,
            iters=args.iters,
            warmup=args.warmup,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
