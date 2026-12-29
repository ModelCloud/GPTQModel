#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Interleaved A/B benchmark for the BF16 FP8 lean epilogue (#10896)."""

from __future__ import annotations

import argparse

import torch

import gptqmodel.nn_modules.qlinear.fp8 as fp8_module
from scripts.bench_ab import ab, format_result, self_check


def _build(size: int) -> tuple[fp8_module.TorchFP8Linear, torch.Tensor]:
    kernel = fp8_module.TorchFP8Linear(
        bits=8,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=size,
        out_features=size,
        bias=False,
        format="float8_e4m3fn",
        weight_scale_method="row",
        weight_scale_semantics="inverse",
        register_buffers=True,
    )
    kernel.weight.copy_(torch.ones((size, size), dtype=torch.float8_e4m3fn))
    kernel.weight_scale_inv.fill_(128.0)
    kernel = kernel.to("cuda").eval()
    kernel.post_init()
    return kernel, torch.ones((1, size), dtype=torch.bfloat16, device="cuda")


def _fp64_oracle(
    kernel: fp8_module.TorchFP8Linear, x: torch.Tensor
) -> torch.Tensor:
    codes = kernel.weight.to(torch.float64)
    scale = kernel.weight_scale_inv.to(torch.float64).view(-1, 1)
    return (x.to(torch.float64) @ (codes / scale).t()).to(x.dtype)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 256, 2048])
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--activation", type=float, default=1.0)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args(argv)

    if args.self_check:
        a = torch.randn(args.size, args.size, device="cuda", dtype=torch.float16)
        b = torch.randn(args.size, args.size, device="cuda", dtype=torch.float16)
        result = self_check(lambda: a @ b, rounds=args.rounds, iters=args.iters)
        print(format_result("A/A control", result))
        return 0 if not result.is_effect else 1

    kernel, base_x = _build(args.size)
    base_x.fill_(args.activation)
    original = fp8_module.fp8_lean_epilogue_supported
    if not original(base_x.device, args.size):
        raise RuntimeError("The Triton lean path is unavailable for this layer.")
    use_new = {"value": False}
    fp8_module.fp8_lean_epilogue_supported = lambda device, width: use_new["value"] and original(device, width)
    try:
        with torch.inference_mode():
            for rows in args.rows:
                x = base_x.repeat(rows, 1).contiguous()
                expected = _fp64_oracle(kernel, x)

                def baseline(x=x):
                    use_new["value"] = False
                    return kernel(x)

                def candidate(x=x):
                    use_new["value"] = True
                    return kernel(x)

                old = baseline()
                new = candidate()
                if not torch.equal(old, new) or not torch.equal(new, expected):
                    raise AssertionError(
                        f"row count {rows}: outputs differ from each other or the FP64 oracle"
                    )
                result = ab(
                    baseline,
                    candidate,
                    rounds=args.rounds,
                    iters=args.iters,
                    warmup=10,
                    warm_gpu_seconds=0.5,
                )
                print(format_result(f"BF16 lean M={rows}", result))
    finally:
        fp8_module.fp8_lean_epilogue_supported = original
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
