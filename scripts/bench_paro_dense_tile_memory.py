#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure Paro dense-fallback tile memory and latency.

The baseline arms reproduce the pre-tiling algorithms in this process so both
arms share the same runtime, allocator, and GPU clock state.  Peak memory is
the delta of ``torch.cuda.max_memory_allocated()`` around one call after a
warm-up; latency uses the alternating protocol in ``scripts/bench_ab.py``.

Run on an idle device (check ``nvidia-smi`` first, and keep the GPU quiet):

    PYTHONPATH=. python scripts/bench_paro_dense_tile_memory.py --device cuda:0

The script runs an A/A self-check first and refuses to report on a biased
measurement unless ``--allow-noisy`` is passed.  Shared GPUs can still shift
individual rounds; compare the reported ``noise`` floor and verdict.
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
    fp32_bias_operand,
    fp32_epilogue_context,
    matmul_fp32_reduce,
)
from gptqmodel.nn_modules.qlinear.paro import ParoLinear
from gptqmodel.nn_modules.qlinear.paro_triton import ParoTritonLinear
from gptqmodel.quantization.paro.modules.triton.gemm import (
    paro_dequantize_triton,
)
from gptqmodel.utils.paro import build_identity_rotation_buffers


MIB = 1024**2

SHAPE_ROWS = {
    "4096x14336": (4096, 14336, [1, 16, 512, 1024, 2048]),
    "8192x8192": (8192, 8192, [1, 16, 256, 512, 1024, 2048]),
    "8192x28672": (8192, 28672, [1, 16, 512, 2048]),
    "2048x8192": (2048, 8192, [1, 512, 1024]),
}


def _make_module(
    cls,
    in_features: int,
    out_features: int,
    *,
    dtype: torch.dtype,
    scale_dtype: torch.dtype,
    device: str,
    seed: int,
    group_size: int = 128,
):
    module = cls(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        register_buffers=True,
        krot=8,
    ).to(device=device, dtype=dtype)
    torch.manual_seed(seed)
    qweight = torch.randint(
        -(2**31),
        2**31 - 1,
        module.qweight.shape,
        dtype=torch.int32,
        device=device,
    )
    qzeros = torch.randint(
        -(2**31),
        2**31 - 1,
        module.qzeros.shape,
        dtype=torch.int32,
        device=device,
    )
    scales = torch.rand(module.scales.shape, dtype=torch.float32, device=device) * 0.5 + 0.25
    module.qweight.copy_(qweight)
    module.qzeros.copy_(qzeros)
    module.scales = scales.to(dtype=scale_dtype)
    module.bias.copy_(torch.randn(out_features, dtype=module.bias.dtype, device=device))
    pairs, theta, channel_scales = build_identity_rotation_buffers(
        in_features=in_features,
        group_size=group_size,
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


def _old_dense_matmul(module, x, compute_dtype):
    """Pre-tiling ``ParoLinear._dense_matmul_for_dtype`` inference arm."""
    weight = module._dequantize_weight_for_inference(x, dtype=compute_dtype)
    bias = module._bias_for_compute(device=x.device)
    flat_x = x.reshape(-1, x.shape[-1])
    bias_addend = None if bias is None else fp32_bias_operand(bias)
    wide_dtype = torch.promote_types(torch.promote_types(flat_x.dtype, weight.dtype), torch.float32)
    if bias_addend is not None:
        wide_dtype = torch.promote_types(wide_dtype, bias_addend.dtype)
    shape = x.shape[:-1] + (weight.shape[1],)
    with fp32_epilogue_context(x.device.type):
        out = torch.mm(flat_x.to(wide_dtype), weight.to(wide_dtype))
        del weight
        if bias_addend is not None:
            if bias_addend.dtype != wide_dtype:
                bias_addend = bias_addend.to(wide_dtype)
            out.add_(bias_addend)
        out = out.to(dtype=x.dtype)
    return out.reshape(shape)


def _old_dense_batch(module, x):
    """Pre-tiling ``ParoLinear._forward_dense_batch`` arm."""
    weight = module._dequantize_weight_for_inference(x, dtype=x.dtype)
    bias = module._bias_for_compute(device=x.device)
    out = torch.mm(x, weight, out_dtype=torch.float32)
    del weight
    if bias is not None:
        bias = bias.float()
        out.add_(bias)
    return out.to(dtype=x.dtype)


def _old_triton_dense(module, rotated):
    """Pre-tiling ``ParoTritonLinear._forward_triton_dense`` arm."""
    if module.scales.dtype == torch.float32 and rotated.dtype in (
        torch.float16,
        torch.bfloat16,
    ):
        weight = paro_dequantize_triton(
            module.qweight,
            module.scales,
            module.qzeros,
            dtype=rotated.dtype,
        )
    else:
        weight = paro_dequantize_triton(module.qweight, module.scales, module.qzeros)
    if weight.dtype != rotated.dtype or weight.device != rotated.device:
        weight = weight.to(device=rotated.device, dtype=rotated.dtype)
    bias = module.bias
    if bias is not None:
        bias_dtype = bias.dtype if _wants_fp32_reduce(rotated) else rotated.dtype
        bias = bias.to(device=rotated.device, dtype=bias_dtype)
    return matmul_fp32_reduce(rotated, weight, bias)


def _peak_delta(fn):
    fn()  # warm the kernels and allocator
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base


def _time_pair(label, old_fn, new_fn, *, rounds, iters, warmup):
    old_peak = _peak_delta(old_fn)
    new_peak = _peak_delta(new_fn)
    result = ab(
        old_fn,
        new_fn,
        rounds=rounds,
        iters=iters,
        warmup=warmup,
        warm_gpu_seconds=0.2,
    )
    print(
        f"{label}: peak old={old_peak / MIB:.1f} MiB "
        f"new={new_peak / MIB:.1f} MiB "
        f"({new_peak / old_peak:.2f}x) | {format_result('latency', result)}"
    )
    return old_peak, new_peak, result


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
        choices=sorted(SHAPE_ROWS),
        help="shape to run; repeatable (default: all)",
    )
    parser.add_argument(
        "--rows",
        default="all",
        help="comma-separated row counts overriding the default matrix",
    )
    parser.add_argument(
        "--paths",
        default="dm,db,td",
        help="comma-separated subset of dm (dense matmul), db (dense batch), td (Triton dense)",
    )
    parser.add_argument(
        "--skip-mismatch",
        action="store_true",
        help="skip the FP16-scale / BF16-activation Triton mismatch case",
    )
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--self-check-only", action="store_true")
    parser.add_argument(
        "--allow-noisy",
        action="store_true",
        help="continue even if the A/A self-check reports an effect",
    )
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        parser.error("CUDA is required for Paro dense-fallback measurement")
    torch.cuda.set_device(torch.device(args.device))
    print(f"device={torch.cuda.get_device_name(torch.cuda.current_device())} torch={torch.__version__}")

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

    paths = {path.strip() for path in args.paths.split(",") if path.strip()}
    shapes = args.shape or sorted(SHAPE_ROWS)
    rows_override = _parse_rows(args.rows)
    results = []
    for shape_name in shapes:
        in_features, out_features, default_rows = SHAPE_ROWS[shape_name]
        rows_list = rows_override or default_rows
        dense = None
        triton = None
        if "dm" in paths or "db" in paths:
            dense = _make_module(
                ParoLinear,
                in_features,
                out_features,
                dtype=torch.float16,
                scale_dtype=torch.float16,
                device=args.device,
                seed=1,
            )
        if "td" in paths:
            triton = _make_module(
                ParoTritonLinear,
                in_features,
                out_features,
                dtype=torch.float16,
                scale_dtype=torch.float32,
                device=args.device,
                seed=2,
            )
        for rows in rows_list:
            x = torch.randn(rows, in_features, dtype=torch.float16, device=args.device)
            with torch.inference_mode():
                if "dm" in paths:
                    results.append(
                        _time_pair(
                            f"{shape_name} rows={rows} dense_matmul",
                            lambda: _old_dense_matmul(dense, x, torch.float32),
                            lambda: dense._dense_matmul_for_dtype(x, torch.float32),
                            rounds=args.rounds,
                            iters=args.iters,
                            warmup=args.warmup,
                        )
                    )
                if "db" in paths:
                    results.append(
                        _time_pair(
                            f"{shape_name} rows={rows} dense_batch",
                            lambda: _old_dense_batch(dense, x),
                            lambda: dense._forward_dense_batch(x),
                            rounds=args.rounds,
                            iters=args.iters,
                            warmup=args.warmup,
                        )
                    )
                if "td" in paths:
                    results.append(
                        _time_pair(
                            f"{shape_name} rows={rows} triton_dense",
                            lambda: _old_triton_dense(triton, x),
                            lambda: triton._forward_triton_dense(x),
                            rounds=args.rounds,
                            iters=args.iters,
                            warmup=args.warmup,
                        )
                    )
            del x
            torch.cuda.empty_cache()
        dense = None
        triton = None
        torch.cuda.empty_cache()

    if not args.skip_mismatch and "td" in paths:
        for rows in (1, 2048):
            in_features, out_features = 4096, 14336
            mismatch = _make_module(
                ParoTritonLinear,
                in_features,
                out_features,
                dtype=torch.bfloat16,
                scale_dtype=torch.float16,
                device=args.device,
                seed=3,
            )
            x = torch.randn(rows, in_features, dtype=torch.bfloat16, device=args.device)
            with torch.inference_mode():
                results.append(
                    _time_pair(
                        f"4096x14336 rows={rows} triton_mismatch",
                        lambda: _old_triton_dense(mismatch, x),
                        lambda: mismatch._forward_triton_dense(x),
                        rounds=args.rounds,
                        iters=args.iters,
                        warmup=args.warmup,
                    )
                )
            del mismatch, x
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
