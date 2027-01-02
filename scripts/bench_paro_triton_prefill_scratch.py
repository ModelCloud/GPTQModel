#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure Paro Triton dense-fallback prefill tiling memory and latency.

The baseline arm reproduces the pre-change ``_forward_triton_dense`` decision
in this process: above 64 rows it decodes the full activation-dtype weight
instead of tiling output columns, and a dtype-mismatch decode uses the old
64 MiB tile budget for small batches.  The candidate arm calls the shipped
``ParoTritonLinear._forward_triton_dense``.  Both arms run in one process with
alternating order through ``scripts/bench_ab.py``.

Run on an idle device:

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. /root/venv/bin/python \
      scripts/bench_paro_triton_prefill_scratch.py --device cuda:0 \
      --rounds 8 --iters 20 --warmup 4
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
    _wants_fp32_reduce,
    matmul_fp32_reduce,
)
from gptqmodel.nn_modules.qlinear.paro import (
    PARO_DENSE_TILE_THRESHOLD_BYTES,
    PARO_TRITON_DENSE_TILE_MAX_COLUMNS,
    PARO_TRITON_DENSE_TILE_MAX_TILES,
    PARO_TRITON_DENSE_TILE_TARGET_BYTES,
    paro_reconstructed_weight_bytes,
    paro_triton_dense_tile_columns,
)
from gptqmodel.nn_modules.qlinear.paro_triton import ParoTritonLinear
from gptqmodel.quantization.paro.modules.dequant import paro_dequantize
from gptqmodel.utils.paro import build_identity_rotation_buffers


MIB = 1024**2
SHAPES = {
    "4096x14336": (4096, 14336, [1, 16, 64, 256, 512, 2048]),
    "8192x28672": (8192, 28672, [1, 16, 64, 256, 512, 2048]),
}


def _make_module(
    in_features: int,
    out_features: int,
    *,
    dtype: torch.dtype,
    scale_dtype: torch.dtype,
    device: str,
    seed: int,
) -> ParoTritonLinear:
    module = ParoTritonLinear(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=True,
        krot=8,
    ).to(device=device, dtype=dtype)
    torch.manual_seed(seed)
    module.qweight.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, module.qweight.shape, dtype=torch.int32, device=device
        )
    )
    module.qzeros.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, module.qzeros.shape, dtype=torch.int32, device=device
        )
    )
    scales = torch.rand(module.scales.shape, dtype=torch.float32, device=device) * 0.5 + 0.25
    module.scales = scales.to(dtype=scale_dtype)
    module.bias.copy_(torch.randn(out_features, dtype=module.bias.dtype, device=device))
    pairs, theta, channel_scales = build_identity_rotation_buffers(
        in_features=in_features,
        group_size=128,
        krot=8,
        dtype=dtype,
        device=device,
    )
    module.pairs.copy_(pairs)
    module.theta.copy_(theta)
    module.channel_scales.copy_(channel_scales)
    module.post_init()
    module.eval()
    return module


def _baseline_triton_dense(module: ParoTritonLinear, rotated: torch.Tensor) -> torch.Tensor:
    """Reproduce the pre-change ``_forward_triton_dense`` decision."""
    direct_dtype = module.scales.dtype == torch.float32 and rotated.dtype in (
        torch.float16,
        torch.bfloat16,
    )
    rows = rotated.numel() // module.in_features
    full_weight_bytes = paro_reconstructed_weight_bytes(
        module.in_features, module.out_features, rotated.dtype
    )
    if full_weight_bytes <= PARO_DENSE_TILE_THRESHOLD_BYTES:
        if direct_dtype:
            weight = paro_dequantize(
                module.qweight, module.scales, module.qzeros, dtype=rotated.dtype
            )
        else:
            weight = paro_dequantize(module.qweight, module.scales, module.qzeros)
        if weight.dtype != rotated.dtype or weight.device != rotated.device:
            weight = weight.to(device=rotated.device, dtype=rotated.dtype)
        bias = module.bias
        if bias is not None:
            bias_dtype = bias.dtype if _wants_fp32_reduce(rotated) else rotated.dtype
            bias = bias.to(device=rotated.device, dtype=bias_dtype)
    else:
        bias_shape_ok = module.bias is None or module.bias.dim() == 1
        same_device = (
            module.qweight.device == rotated.device
            and module.scales.device == rotated.device
            and module.qzeros.device == rotated.device
        )
        tile_columns = (
            paro_triton_dense_tile_columns(
                module.in_features,
                module.out_features,
                rotated.dtype,
                rows=rows,
                target_bytes=PARO_TRITON_DENSE_TILE_TARGET_BYTES,
                max_columns=PARO_TRITON_DENSE_TILE_MAX_COLUMNS,
                max_tiles=PARO_TRITON_DENSE_TILE_MAX_TILES,
            )
            if (
                not module._needs_dense_autograd(rotated)
                and module.bits == 4
                and bias_shape_ok
                and 0 < rows <= 64
            )
            else module.out_features
        )
        if tile_columns < module.out_features:
            return module._forward_triton_dense_tiled(rotated, tile_columns, direct_dtype)
        if (
            same_device
            and module.bits == 4
            and not direct_dtype
            and module.scales.dtype != rotated.dtype
        ):
            weight = module._dequantize_triton_cast_streamed(rotated)
        elif direct_dtype:
            weight = paro_dequantize(
                module.qweight, module.scales, module.qzeros, dtype=rotated.dtype
            )
        else:
            weight = paro_dequantize(module.qweight, module.scales, module.qzeros)
        if weight.dtype != rotated.dtype or weight.device != rotated.device:
            weight = weight.to(device=rotated.device, dtype=rotated.dtype)
        bias = module._prepare_triton_bias(rotated)

    if rows >= module.PARO_TRITON_DENSE_RELEASE_MIN_ROWS and module._can_release_weight_before_cast(
        rotated, bias
    ):
        shape = rotated.shape[:-1] + (module.out_features,)
        chunk_rows = module._wide_row_chunk_rows(rotated, weight)
        if chunk_rows < rows:
            flat_x = rotated.reshape(-1, rotated.shape[-1])
            out = torch.empty(
                (rows, module.out_features),
                dtype=rotated.dtype,
                device=rotated.device,
            )
            for start in range(0, rows, chunk_rows):
                stop = min(start + chunk_rows, rows)
                wide = module._wide_matmul(flat_x[start:stop], weight, bias)
                out[start:stop].copy_(wide)
                del wide
            del weight
            return out if out.shape == shape else out.reshape(shape)
        wide = module._wide_matmul(rotated, weight, bias)
        del weight
        out = wide.to(dtype=rotated.dtype)
        return out if out.shape == shape else out.reshape(shape)
    return matmul_fp32_reduce(rotated, weight, bias)


def _peak_delta(fn) -> int:
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


def _parse_rows(value: str) -> list[int] | None:
    if value == "all":
        return None
    return [int(item) for item in value.split(",")]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--shape",
        action="append",
        choices=sorted(SHAPES),
        help="shape to run; repeatable (default: all)",
    )
    parser.add_argument("--rows", default="all")
    parser.add_argument(
        "--cases",
        default="direct,mismatch",
        help="comma-separated subset of direct (FP32 scales -> FP16) and mismatch (FP16 scales -> BF16)",
    )
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--self-check-only", action="store_true")
    parser.add_argument("--allow-noisy", action="store_true")
    args = parser.parse_args(argv)

    if torch.cuda.is_available():
        torch.cuda.set_device(torch.device(args.device))

    cases = []
    for name in args.cases.split(","):
        if name == "direct":
            cases.append((name, torch.float16, torch.float32))
        elif name == "mismatch":
            cases.append((name, torch.bfloat16, torch.float16))
        else:
            raise ValueError(f"unknown case: {name}")

    selected_shapes = args.shape or list(SHAPES)
    if args.self_check_only:
        in_f, out_f, _ = SHAPES[selected_shapes[0]]
        module = _make_module(
            in_f, out_f, dtype=torch.float16, scale_dtype=torch.float32, device=args.device, seed=0
        )
        x = torch.randn(64, in_f, dtype=torch.float16, device=args.device)
        with torch.inference_mode():
            result = self_check(
                lambda: module._forward_triton_dense(x),
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
            )
        print(f"A/A self-check: speedup={result.speedup:.3f} noise={result.noise_floor*100:.1f}%")
        return 0

    self_check_result = None
    if selected_shapes:
        in_f, out_f, _ = SHAPES[selected_shapes[0]]
        module = _make_module(
            in_f, out_f, dtype=torch.float16, scale_dtype=torch.float32, device=args.device, seed=0
        )
        x = torch.randn(64, in_f, dtype=torch.float16, device=args.device)
        with torch.inference_mode():
            self_check_result = self_check(
                lambda: module._forward_triton_dense(x),
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
            )
        module = x = None
        torch.cuda.empty_cache()
        print(
            f"A/A self-check: speedup={self_check_result.speedup:.3f} "
            f"noise={self_check_result.noise_floor*100:.1f}%"
        )
        if self_check_result.is_effect and not args.allow_noisy:
            print("self-check bias exceeds noise; rerun on a quieter device or pass --allow-noisy")
            return 1

    for shape_name in selected_shapes:
        in_f, out_f, default_rows = SHAPES[shape_name]
        rows_list = _parse_rows(args.rows) or default_rows
        for case_name, dtype, scale_dtype in cases:
            module = _make_module(
                in_f, out_f, dtype=dtype, scale_dtype=scale_dtype, device=args.device, seed=7
            )
            for rows in rows_list:
                x = torch.randn(rows, in_f, dtype=dtype, device=args.device)
                with torch.inference_mode():
                    before = _baseline_triton_dense(module, x)
                    after = module._forward_triton_dense(x)
                    diff = (before.float() - after.float()).abs().max().item()
                    peak_before = _peak_delta(lambda: _baseline_triton_dense(module, x))
                    peak_after = _peak_delta(lambda: module._forward_triton_dense(x))
                    result = ab(
                        lambda: _baseline_triton_dense(module, x),
                        lambda: module._forward_triton_dense(x),
                        rounds=args.rounds,
                        iters=args.iters,
                        warmup=args.warmup,
                        warm_gpu_seconds=0.2,
                    )
                print(
                    f"{shape_name} {case_name} rows={rows}: "
                    f"peak {peak_before/MIB:.1f} -> {peak_after/MIB:.1f} MiB "
                    f"({(peak_before - peak_after)/MIB:.1f} saved) | "
                    f"{format_result('latency', result)} | maxdiff={diff:.4g}"
                )
                x = before = after = None
            module = None
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
