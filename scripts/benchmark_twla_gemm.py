#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Per-shape throughput for the TWLA ternary GEMM.

Builds synthetic packed checkpoints, so no model download is required. Each
row reports the fused GPU kernel against the portable per-group Torch path
for the same module and input. Decode rows (1 and 16 tokens) and prefill rows
(128 to 2048 tokens) use the same weights.

Example:
    python scripts/benchmark_twla_gemm.py --device cuda:0 --dtype float16
"""

from __future__ import annotations

import argparse
import statistics
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

import gptqmodel.nn_modules.qlinear.twla as twla_module
from gptqmodel.quantization.twla import pack_trits


TwlaTorchLinear = twla_module.TwlaTorchLinear

DEFAULT_SHAPES = (
    (4096, 4096, 128),
    (4096, 11008, 128),
    (11008, 4096, 128),
)
DEFAULT_ROWS = (1, 16, 128, 512, 2048)


def _parse_shape(value: str) -> tuple[int, int, int]:
    parts = value.replace("x", ",").split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("a shape is in_features,out_features,group_size")
    return tuple(int(part) for part in parts)


def _build(
    in_features: int,
    out_features: int,
    group_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> TwlaTorchLinear:
    generator = torch.Generator(device=device).manual_seed(20261207)
    kernel = TwlaTorchLinear(
        bits=2,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        group_size=group_size,
        sym=False,
        desc_act=False,
        dtype=dtype,
        bias_dtype=dtype,
        register_buffers=False,
    )
    kernel = kernel.to(device)
    kernel._allocate_buffers(bias=False, device=device)
    with torch.no_grad():
        groups = 1 if group_size == -1 else (in_features + group_size - 1) // group_size
        trits = torch.randint(
            -1,
            2,
            (out_features, in_features),
            generator=generator,
            device=device,
            dtype=torch.int8,
        )
        kernel.qweight.copy_(pack_trits(trits))
        kernel.scales.copy_(
            (torch.randn(groups, out_features, generator=generator, device=device) * 0.05).to(
                torch.float16
            )
        )
        kernel.shifts.copy_(
            (torch.randn(groups, out_features, generator=generator, device=device) * 0.01).to(
                torch.float16
            )
        )
        if group_size == -1:
            kernel.g_idx.zero_()
        else:
            kernel.g_idx.copy_(
                (
                    torch.arange(in_features, device=device, dtype=torch.int32)
                    // group_size
                ).to(torch.int32)
            )
        kernel.twla_enabled.zero_()
        kernel.act_bits.fill_(16)
        kernel.act_clip.fill_(1.0)
    kernel.post_init()
    return kernel.eval()


@contextmanager
def _portable_path():
    real = twla_module._twla_gpu_gemm
    twla_module._twla_gpu_gemm = lambda: None
    try:
        yield
    finally:
        twla_module._twla_gpu_gemm = real


def _time(fn, iters: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16"))
    parser.add_argument(
        "--shape",
        dest="shapes",
        action="append",
        type=_parse_shape,
        help="in_features,out_features,group_size (repeatable)",
    )
    parser.add_argument(
        "--rows", type=int, nargs="+", default=list(DEFAULT_ROWS), help="token counts"
    )
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type != "cuda":
        parser.error("this benchmark requires a CUDA or ROCm device")
    dtype = getattr(torch, args.dtype)
    shapes = args.shapes or list(DEFAULT_SHAPES)

    print(
        f"device={device} dtype={args.dtype} "
        f"fused={twla_module._twla_gpu_gemm() is not None}"
    )
    print()
    print("| in_features | out_features | rows | portable ms | fused ms | speedup |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: |")
    for in_features, out_features, group_size in shapes:
        module = _build(in_features, out_features, group_size, dtype, device)
        for rows in args.rows:
            x = torch.randn(rows, in_features, device=device, dtype=dtype)
            call = partial(module, x)
            with torch.inference_mode():
                fused = _time(call, args.iters, args.warmup)
                with _portable_path():
                    portable = _time(call, args.iters, args.warmup)
            print(
                f"| {in_features} | {out_features} | {rows} | "
                f"{portable:.3f} | {fused:.3f} | {portable / fused:.2f}x |"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
