#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare W4A native strided-operand scratch before and after stride reads.

The baseline arms reproduce the pre-change implementation in the same process:
each strided operand is copied to a contiguous tensor before the native launch.
The candidate arms pass the caller's strides directly.  Peak CUDA memory is
``torch.cuda.max_memory_allocated`` above the caller's operands; latency uses
the alternating protocol in ``scripts/bench_ab.py``.

Usage:
    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_w4a_strided_scratch.py --rounds 8 --iters 20
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


try:
    from scripts.bench_ab import ab, format_result
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result

from gptqmodel.nn_modules.qlinear import w4a_cuda, w4a_nvfp4_cuda
from gptqmodel.nn_modules.qlinear.w4a_floatx import W4AFP8Linear


MIB = 1024 * 1024


def _peak_mib(fn):
    with torch.inference_mode():
        out = fn()
        del out
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        out = fn()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
        del out
    return peak / MIB


def _padded_rows(rows, width, dtype, extra=8):
    base = torch.randn((rows, width + extra), device="cuda", dtype=dtype)
    return base[:, :width]


def _column_strided(rows, width, dtype):
    base = torch.randn((rows, width * 2), device="cuda", dtype=dtype)
    return base[:, ::2]


def _bits_equal(left, right):
    if isinstance(left, tuple):
        return len(left) == len(right) and all(_bits_equal(a, b) for a, b in zip(left, right))
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    if left.dtype.is_floating_point:
        int_dtype = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[left.element_size()]
        return torch.equal(left.contiguous().view(int_dtype), right.contiguous().view(int_dtype))
    return torch.equal(left, right)


def _report(name, baseline, candidate, rounds, iters):
    with torch.inference_mode():
        expected = baseline()
        actual = candidate()
        if not _bits_equal(expected, actual):
            raise AssertionError(f"{name}: candidate output differs from baseline")
        del expected, actual
    before = _peak_mib(baseline)
    after = _peak_mib(candidate)
    result = ab(baseline, candidate, rounds=rounds, iters=iters, warm_gpu_seconds=0.4)
    print(f"{name:36s} peak {before:7.2f} -> {after:7.2f} MiB  {format_result('', result).strip()}")


def _old_prepacked(q, row_scale, weight, scales, bias, output_dtype):
    q = q.contiguous()
    if q.data_ptr() % 4:
        q = q.clone()
    return w4a_cuda.fp8_linear_prepacked(
        q,
        row_scale.contiguous(),
        weight.contiguous(),
        scales.contiguous(),
        bias.contiguous() if bias is not None else None,
        output_dtype,
    )


def _layer(k, n):
    layer = (
        W4AFP8Linear(
            bits=4,
            group_size=128,
            sym=True,
            desc_act=False,
            in_features=k,
            out_features=n,
            bias=True,
        )
        .cuda()
        .eval()
    )
    layer.qweight.fill_(0x99999999 - 2**32)
    layer.qzeros.fill_(0x77777777)
    layer.scales.fill_(0.03125)
    layer.bias.fill_(0.0625)
    layer.post_init()
    return layer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--out", type=int, default=4096)
    parser.add_argument("--recipe", default="least_squares")
    args = parser.parse_args(argv)

    if not torch.cuda.is_available() or torch.version.hip is not None:
        raise SystemExit("W4A native kernels require an NVIDIA CUDA device")
    device = torch.device("cuda")
    print(
        f"device={torch.cuda.get_device_name(device)} "
        f"cap={torch.cuda.get_device_capability(device)} torch={torch.__version__} "
        f"rounds={args.rounds} iters={args.iters} width={args.width} "
        f"out={args.out} recipe={args.recipe}"
    )
    k, n = args.width, args.out
    dtype = torch.bfloat16
    torch.manual_seed(0)

    weight_fp8 = (torch.arange(k * n, device=device).reshape(k, n) % 5 - 2).to(torch.float8_e4m3fn)
    weight_packed = torch.zeros((k // 8, n), device=device, dtype=torch.int32)
    scales = torch.ones((k // 128, n), device=device, dtype=torch.float32)
    bias = torch.zeros((n,), device=device, dtype=torch.float32)
    global_scale = torch.tensor(0.125, device=device, dtype=torch.float32)

    weight_rows = torch.empty((k, n + 8), device=device, dtype=weight_fp8.dtype)[:, :n]
    weight_rows.copy_(weight_fp8)
    weight_packed_rows = torch.empty((k // 8, n + 8), device=device, dtype=torch.int32)[:, :n]
    weight_packed_rows.copy_(weight_packed)
    layer = _layer(k, n)

    for rows in (16, 2048):
        x_padded = _padded_rows(rows, k, dtype)
        x_cols = _column_strided(rows, k, dtype)

        _report(
            f"fp8_pack padded M={rows}",
            lambda: w4a_cuda.fp8_pack(x_padded.contiguous()),
            lambda: w4a_cuda.fp8_pack(x_padded),
            args.rounds,
            args.iters,
        )
        _report(
            f"fp8_pack col-stride M={rows}",
            lambda: w4a_cuda.fp8_pack(x_cols.contiguous()),
            lambda: w4a_cuda.fp8_pack(x_cols),
            args.rounds,
            args.iters,
        )
        _report(
            f"fp8_linear padded M={rows}",
            lambda: w4a_cuda.fp8_linear(x_padded.contiguous(), weight_fp8, scales, bias),
            lambda: w4a_cuda.fp8_linear(x_padded, weight_fp8, scales, bias),
            args.rounds,
            args.iters,
        )
        _report(
            f"fp8_linear col-stride M={rows}",
            lambda: w4a_cuda.fp8_linear(x_cols.contiguous(), weight_fp8, scales, bias),
            lambda: w4a_cuda.fp8_linear(x_cols, weight_fp8, scales, bias),
            args.rounds,
            args.iters,
        )

        q = (torch.arange(rows * k, device=device).reshape(rows, k) % 3 - 1).to(torch.float8_e4m3fn)
        row_scale = torch.ones((rows,), device=device, dtype=torch.float32)
        q_rows = torch.empty((rows, k + 8), device=device, dtype=q.dtype)[:, :k]
        q_rows.copy_(q)
        q_cols = torch.empty((rows, k * 2), device=device, dtype=q.dtype)[:, ::2]
        q_cols.copy_(q)

        _report(
            f"fp8_prepacked q rows M={rows}",
            lambda: _old_prepacked(q_rows, row_scale, weight_fp8, scales, bias, dtype),
            lambda: w4a_cuda.fp8_linear_prepacked(q_rows, row_scale, weight_fp8, scales, bias, dtype),
            args.rounds,
            args.iters,
        )
        _report(
            f"fp8_prepacked q cols M={rows}",
            lambda: _old_prepacked(q_cols, row_scale, weight_fp8, scales, bias, dtype),
            lambda: w4a_cuda.fp8_linear_prepacked(q_cols, row_scale, weight_fp8, scales, bias, dtype),
            args.rounds,
            args.iters,
        )
        _report(
            f"fp8_prepacked weight rows M={rows}",
            lambda: _old_prepacked(q, row_scale, weight_rows, scales, bias, dtype),
            lambda: w4a_cuda.fp8_linear_prepacked(q, row_scale, weight_rows, scales, bias, dtype),
            args.rounds,
            args.iters,
        )
        _report(
            f"fp8_prepacked packed rows M={rows}",
            lambda: _old_prepacked(q, row_scale, weight_packed_rows, scales, bias, dtype),
            lambda: w4a_cuda.fp8_linear_prepacked(q, row_scale, weight_packed_rows, scales, bias, dtype),
            args.rounds,
            args.iters,
        )

        scales_cols = torch.empty((k // 128, n * 2), device=device, dtype=scales.dtype)[:, ::2]
        scales_cols.copy_(scales)
        row_scale_strided = torch.empty((rows * 2,), device=device, dtype=row_scale.dtype)[::2]
        row_scale_strided.copy_(row_scale)
        bias_strided = torch.empty((n * 2,), device=device, dtype=bias.dtype)[::2]
        bias_strided.copy_(bias)
        _report(
            f"fp8_prepacked scales/bias M={rows}",
            lambda: _old_prepacked(q, row_scale_strided, weight_fp8, scales_cols, bias_strided, dtype),
            lambda: w4a_cuda.fp8_linear_prepacked(q, row_scale_strided, weight_fp8, scales_cols, bias_strided, dtype),
            args.rounds,
            args.iters,
        )

        _report(
            f"nvfp4_pack padded M={rows}",
            lambda: w4a_nvfp4_cuda.nvfp4_pack_and_swizzle(x_padded.contiguous(), global_scale, recipe=args.recipe),
            lambda: w4a_nvfp4_cuda.nvfp4_pack_and_swizzle(x_padded, global_scale, recipe=args.recipe),
            args.rounds,
            args.iters,
        )
        _report(
            f"nvfp4_pack col-stride M={rows}",
            lambda: w4a_nvfp4_cuda.nvfp4_pack_and_swizzle(x_cols.contiguous(), global_scale, recipe=args.recipe),
            lambda: w4a_nvfp4_cuda.nvfp4_pack_and_swizzle(x_cols, global_scale, recipe=args.recipe),
            args.rounds,
            args.iters,
        )

        x_plain = torch.randn((rows, k), device=device, dtype=dtype)
        codes, code_scales = w4a_nvfp4_cuda.nvfp4_pack_and_swizzle(x_plain, global_scale, recipe=args.recipe)
        codes_rows = torch.empty((rows, codes.shape[1] + 8), device=device, dtype=codes.dtype)[:, : codes.shape[1]]
        codes_rows.view(torch.uint8).copy_(codes.view(torch.uint8))
        scales_cols = torch.empty(
            (code_scales.shape[0], code_scales.shape[1] * 2),
            device=device,
            dtype=code_scales.dtype,
        )[:, ::2]
        scales_cols.view(torch.uint8).copy_(code_scales.view(torch.uint8))
        _report(
            f"nvfp4_decode strided M={rows}",
            lambda: w4a_nvfp4_cuda.nvfp4_decode(
                codes_rows.contiguous(),
                scales_cols.contiguous(),
                global_scale,
                k,
                dtype,
            ),
            lambda: w4a_nvfp4_cuda.nvfp4_decode(codes_rows, scales_cols, global_scale, k, dtype),
            args.rounds,
            args.iters,
        )

        _report(
            f"W4AFP8Linear padded M={rows}",
            lambda: layer(x_padded.contiguous()),
            lambda: layer(x_padded),
            args.rounds,
            args.iters,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
