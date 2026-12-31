#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure AWQ Triton dense-fallback scratch and latency before/after.

The baseline arm reproduces the pre-tiling dense algorithm in this process, so
both arms share the same allocator, GPU clock and runtime. Peak memory is the
delta of ``torch.cuda.max_memory_allocated`` around one call after a warm-up;
latency uses the alternating protocol in ``scripts/bench_ab.py``.

Run on an idle GPU:

    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. /root/venv/bin/python \\
        scripts/bench_awq_triton_dense_scratch.py --device cuda:0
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

from gptqmodel.nn_modules.qlinear._numerics import (
    fp32_bias_operand,
    fp32_epilogue_context,
    matmul_fp32_reduce,
)
from gptqmodel.nn_modules.qlinear.gemm_awq_triton import (
    _AWQ_DENSE_TILE_BYTES,
    _decode_awq_tile,
    _dense_awq_forward,
    _dense_chunk_rows,
)


MIB = 1024 * 1024
GROUP_SIZE = 128

CASES = {
    "decode-fp16": (1, 4096, 11008, torch.float16, torch.float16, torch.float16),
    "decode-fp32-scale": (1, 4096, 11008, torch.float16, torch.float32, torch.float32),
    "prefill-fast-wide": (2048, 4096, 11008, torch.float16, torch.float16, torch.float16),
    "prefill-fast-wide-4096": (4096, 4096, 11008, torch.float16, torch.float16, torch.float16),
    "prefill-fast-narrow": (2048, 4096, 8192, torch.float16, torch.float16, torch.float16),
    "prefill-wide-scale": (2048, 4096, 11008, torch.float16, torch.float32, torch.float32),
    "prefill-wide-scale-4096": (4096, 4096, 11008, torch.float16, torch.float32, torch.float32),
    "prefill-full-weight": (2048, 4096, 4096, torch.float16, torch.float16, torch.float16),
}


def _legacy_dense_awq_forward(x, qweight, qzeros, scales, bias, group):
    """Pre-tiling dense fallback: one K-chunked FP32/FP64 output plane."""

    rows, in_features = x.shape
    out_features = scales.shape[1]
    fast_half = x.dtype == scales.dtype == torch.float16
    bias_addend = None if bias is None else fp32_bias_operand(bias, x.device)
    can_repair = (
        not fast_half
        and group % 32 == 0
        and (bias_addend is None or (bias_addend.shape == (out_features,) and bias_addend.dtype != torch.float64))
        and max(
            x.numel(),
            rows * out_features,
            qweight.numel(),
            scales.numel(),
        )
        < 2**31
    )
    if fast_half:
        decode_dtype = torch.float16
    else:
        decode_dtype = torch.float32 if can_repair else torch.float64
    compute_dtype = torch.promote_types(decode_dtype, torch.float32)
    if fast_half and bias_addend is not None:
        compute_dtype = torch.promote_types(compute_dtype, bias_addend.dtype)
    chunk_rows = _dense_chunk_rows(in_features, out_features, group, decode_dtype.itemsize)

    if fast_half and chunk_rows == in_features:
        weight = _decode_awq_tile(qweight, qzeros, scales, 0, in_features, group, decode_dtype)
        if bias is not None:
            return matmul_fp32_reduce(x, weight, bias)
        with fp32_epilogue_context(x.device.type):
            return torch.mm(x, weight)

    out = torch.zeros((rows, out_features), dtype=compute_dtype, device=x.device)
    with fp32_epilogue_context(x.device.type):
        for start in range(0, in_features, chunk_rows):
            stop = min(start + chunk_rows, in_features)
            weight = _decode_awq_tile(qweight, qzeros, scales, start, stop, group, decode_dtype)
            x_chunk = x[:, start:stop]
            if fast_half and compute_dtype == torch.float32:
                out.add_(torch.mm(x_chunk, weight, out_dtype=torch.float32))
            else:
                out.addmm_(x_chunk.to(compute_dtype), weight.to(compute_dtype))
            del weight
    if can_repair:
        from gptqmodel.quantization.awq.modules.triton.gemm import (
            awq_dense_range_flag,
            repair_awq_dense_output,
        )

        range_flag = awq_dense_range_flag(x, scales)
        return repair_awq_dense_output(x, qweight, scales, qzeros, group, out, range_flag, bias_addend)
    if bias_addend is not None:
        out.add_(bias_addend)
    return out.to(x.dtype)


def _buffers(rows, in_features, out_features, activation_dtype, scale_dtype, bias_dtype):
    generator = torch.Generator(device="cpu").manual_seed(17)
    qweight = torch.randint(
        -(2**31),
        2**31 - 1,
        (in_features, out_features // 8),
        dtype=torch.int32,
        generator=generator,
    ).cuda()
    qzeros = torch.randint(
        -(2**31),
        2**31 - 1,
        (in_features // GROUP_SIZE, out_features // 8),
        dtype=torch.int32,
        generator=generator,
    ).cuda()
    scales = (
        (
            torch.rand(
                (in_features // GROUP_SIZE, out_features),
                dtype=torch.float32,
                generator=generator,
            )
            * 0.02
            + 0.001
        )
        .to(scale_dtype)
        .cuda()
    )
    x = torch.randn(rows, in_features, dtype=torch.float32, generator=generator).to(activation_dtype).cuda()
    bias = (torch.randn(out_features, dtype=torch.float32, generator=generator) * 0.1).to(bias_dtype).cuda()
    return x, qweight, qzeros, scales, bias


def _peak_delta(fn):
    fn()
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del out
    return peak


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--case",
        action="append",
        choices=sorted(CASES),
        help="case to run; repeatable (default: all)",
    )
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--self-check-only", action="store_true")
    parser.add_argument(
        "--allow-noisy",
        action="store_true",
        help="continue even if the A/A self-check reports an effect",
    )
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        parser.error("CUDA is required for AWQ Triton dense measurement")
    torch.cuda.set_device(torch.device(args.device))
    print(
        f"device={torch.cuda.get_device_name(torch.cuda.current_device())} "
        f"torch={torch.__version__} tile_bytes={_AWQ_DENSE_TILE_BYTES // MIB}MiB"
    )

    def self_check_work():
        a = torch.randn(512, 512, dtype=torch.float16, device=args.device)
        b = torch.randn(512, 512, dtype=torch.float16, device=args.device)
        return lambda: torch.mm(a, b)

    check = self_check(
        self_check_work(),
        rounds=max(6, args.rounds),
        iters=max(20, args.iters),
        warm_gpu_seconds=0.2,
    )
    print(format_result("A/A self-check", check))
    if check.is_effect and not args.allow_noisy:
        print("A/A self-check exceeded its noise floor; rerun on an idle GPU.")
        return 1
    if args.self_check_only:
        return 0

    for name in args.case or sorted(CASES):
        rows, in_features, out_features, act_dtype, scale_dtype, bias_dtype = CASES[name]
        x, qweight, qzeros, scales, bias = _buffers(
            rows,
            in_features,
            out_features,
            act_dtype,
            scale_dtype,
            bias_dtype,
        )

        def old(x=x, qweight=qweight, qzeros=qzeros, scales=scales, bias=bias):
            return _legacy_dense_awq_forward(x, qweight, qzeros, scales, bias, GROUP_SIZE)

        def new(x=x, qweight=qweight, qzeros=qzeros, scales=scales, bias=bias):
            return _dense_awq_forward(
                x,
                qweight,
                qzeros,
                scales,
                bias,
                GROUP_SIZE,
            )

        old_peak = _peak_delta(old)
        new_peak = _peak_delta(new)
        result = ab(
            old,
            new,
            rounds=args.rounds,
            iters=args.iters,
            warmup=args.warmup,
            warm_gpu_seconds=0.2,
        )
        print(
            f"{name} M={rows} K={in_features} N={out_features}: "
            f"peak old={old_peak / MIB:.2f} MiB new={new_peak / MIB:.2f} MiB "
            f"| {format_result('latency', result)}"
        )
        del x, qweight, qzeros, scales
        del bias
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
