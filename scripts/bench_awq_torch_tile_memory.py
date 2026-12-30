#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure AWQ Torch tiled-forward peak memory and latency.

The baseline arm reproduces the pre-tiling full-weight forward in this
process; the candidate arm calls the installed ``AwqTorchLinear.forward``.
Peak memory is a synchronized ``torch.cuda.max_memory_allocated`` delta after
a warm-up, and latency uses the alternating protocol in ``scripts/bench_ab.py``.

Run on an idle device:

    PYTHONPATH=. python scripts/bench_awq_torch_tile_memory.py --device cuda:0
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


try:
    from scripts.bench_ab import ab, format_result, self_check
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result, self_check

from gptqmodel.nn_modules.qlinear._numerics import (
    autocast_active,
    linear_wide_bias,
    matmul_fp32_reduce,
)
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear


MIB = 1024**2

SHAPE_ROWS = {
    "4096x4096": (4096, 4096, [1, 2048]),
    "4096x11008": (4096, 11008, [1, 16, 128, 2048, 4096]),
    "4096x28672": (4096, 28672, [1, 2048]),
    "8192x28672": (8192, 28672, [1, 2048]),
}


def _make_module(
    in_features: int,
    out_features: int,
    *,
    dtype: torch.dtype,
    device: str,
    seed: int,
    group_size: int = 128,
) -> AwqTorchLinear:
    module = AwqTorchLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        dtype=dtype,
        register_buffers=True,
    ).to(device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    module.qweight.copy_(
        torch.randint(
            -(2**31),
            2**31 - 1,
            module.qweight.shape,
            dtype=torch.int32,
            device=device,
            generator=generator,
        )
    )
    module.qzeros.zero_()
    module.scales.copy_(
        torch.rand(module.scales.shape, dtype=dtype, device=device, generator=generator)
        * 0.05
        + 0.01
    )
    module.bias.copy_(
        torch.randn(module.bias.shape, dtype=dtype, device=device, generator=generator)
        * 0.05
    )
    module.post_init()
    module.eval()
    return module


def _full_forward(module: AwqTorchLinear, x: torch.Tensor) -> torch.Tensor:
    """Pre-tiling arm: reconstruct the full output-column weight once."""

    input_dtype = x.dtype
    compute_dtype = (
        input_dtype
        if input_dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        else torch.float16
    )
    shape = x.shape[:-1] + (module.out_features,)
    x_flat = x.reshape(-1, x.shape[-1])
    if x_flat.dtype != compute_dtype or not x_flat.is_contiguous():
        x_flat = x_flat.to(dtype=compute_dtype).contiguous()
    decode_dtype = module._decode_dtype_for_activation(compute_dtype)
    weight = module._dequantize_weight_for_inference(x_flat, dtype=decode_dtype)
    bias = module._bias_for_compute(device=x.device)
    half_compute = compute_dtype in (torch.float16, torch.bfloat16)
    wide_autocast_bias = (
        bias is not None and half_compute and autocast_active(x.device.type)
    )
    if half_compute and weight.dtype == compute_dtype and not wide_autocast_bias:
        output = matmul_fp32_reduce(x_flat, weight, bias=bias)
    else:
        output = linear_wide_bias(x_flat, weight.t(), bias)
    if output.dtype != input_dtype:
        output = output.to(dtype=input_dtype)
    return output.reshape(shape)


def _peak_delta_mib(fn) -> float:
    with torch.inference_mode():
        fn()
        fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with torch.inference_mode():
        out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del out
    return peak / MIB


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
        parser.error("CUDA is required for AWQ Torch tiled-forward measurement")
    torch.cuda.set_device(torch.device(args.device))
    print(
        f"device={torch.cuda.get_device_name(torch.cuda.current_device())} "
        f"torch={torch.__version__}"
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

    shapes = args.shape or sorted(SHAPE_ROWS)
    rows_override = _parse_rows(args.rows)
    for shape_name in shapes:
        in_features, out_features, default_rows = SHAPE_ROWS[shape_name]
        rows_list = rows_override or default_rows
        module = _make_module(
            in_features,
            out_features,
            dtype=torch.float16,
            device=args.device,
            seed=17,
        )
        for rows in rows_list:
            x = torch.randn(
                rows,
                in_features,
                dtype=torch.float16,
                device=args.device,
            )
            def old(module=module, x=x):
                return _full_forward(module, x)

            def new(module=module, x=x):
                return module(x)

            old_peak = _peak_delta_mib(old)
            new_peak = _peak_delta_mib(new)
            result = ab(
                old,
                new,
                rounds=args.rounds,
                iters=args.iters,
                warmup=args.warmup,
                warm_gpu_seconds=0.2,
            )
            print(
                f"{shape_name} M={rows}: peak old={old_peak:.2f} MiB "
                f"new={new_peak:.2f} MiB | {format_result('latency', result)}"
            )
        del module
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
