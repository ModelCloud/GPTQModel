#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure legacy AWQ GEMM peak transient memory and latency.

Usage:
    CUDA_VISIBLE_DEVICES=1 /root/venv/bin/python scripts/bench_awq_gemm_scratch.py

The script builds packed AWQ buffers and measures the large-M forward path,
the FP32-scale wide-bias fallback and the input-gradient backward path.
Peak memory is a synchronized ``torch.cuda.max_memory_allocated`` delta over
the resident packed module and input; backward peaks isolate the input-gradient
pass after building the forward graph, so forward and backward scratch are not
confused. Latency is the median of synchronized CUDA-event runs. Run the same
script on the pre-change tree to compare.
"""

from __future__ import annotations

import argparse
import importlib.util
import statistics
import sys
from pathlib import Path

import torch

from gptqmodel.nn_modules.qlinear.gemm_awq import AwqGEMMLinear


GROUP_SIZE = 128


def _build_module(
    cls, in_features, out_features, *, scale_dtype, bias_dtype, has_bias=True
):
    module = cls(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=has_bias,
        register_buffers=True,
    ).cuda().eval()
    module.qweight.copy_(
        torch.randint(
            0, 2**31 - 1, module.qweight.shape, device="cuda", dtype=torch.int32
        )
    )
    module.qzeros.copy_(
        torch.randint(
            0, 2**31 - 1, module.qzeros.shape, device="cuda", dtype=torch.int32
        )
    )
    module.scales = (
        torch.rand((in_features // GROUP_SIZE, out_features), device="cuda") * 0.5
        + 0.5
    ).to(scale_dtype)
    if has_bias:
        module.bias = torch.randn(out_features, device="cuda", dtype=bias_dtype)
    else:
        module.bias = None
    return module


def _load_baseline_cls(root: str):
    """Load ``gemm_awq.py`` from another checkout for interleaved A/B timing."""

    path = Path(root).resolve() / "gptqmodel/nn_modules/qlinear/gemm_awq.py"
    name = "gptqmodel.nn_modules.qlinear._baseline_gemm_awq"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    module.__package__ = "gptqmodel.nn_modules.qlinear"
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.AwqGEMMLinear


def _clone_module(cls, source):
    has_bias = source.bias is not None
    target = cls(
        bits=4,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=source.in_features,
        out_features=source.out_features,
        bias=has_bias,
        register_buffers=True,
    ).cuda().eval()
    target.qweight.copy_(source.qweight)
    target.qzeros.copy_(source.qzeros)
    target.scales = source.scales.clone()
    target.bias = source.bias.clone() if has_bias else None
    return target


def _peak_mib(fn, *, warmups=3) -> float:
    with torch.inference_mode():
        for _ in range(warmups):
            fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    with torch.inference_mode():
        fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / 2**20


def _backward_peak_mib(module, x, grad_output, *, warmups=2) -> float:
    for _ in range(warmups):
        x.grad = None
        module.zero_grad(set_to_none=True)
        module(x).backward(grad_output)
    x.grad = None
    module.zero_grad(set_to_none=True)
    out = module(x)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out.backward(grad_output)
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / 2**20


def _backward_timer(module, x, grad_output):
    x.grad = None
    module.zero_grad(set_to_none=True)
    out = module(x)

    def run():
        x.grad = None
        out.backward(grad_output, retain_graph=True)

    return run


def _median_ms(fn, repeats: int = 10) -> float:
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument(
        "--baseline-root",
        help="checkout path containing the pre-change gemm_awq.py for A/B timing",
    )
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()
    torch.cuda.set_device(torch.device(args.device))

    baseline_cls = (
        _load_baseline_cls(args.baseline_root) if args.baseline_root else None
    )
    if baseline_cls is not None:
        from scripts.bench_ab import ab, format_result

    print(f"device={torch.cuda.get_device_name()} torch={torch.__version__}")
    if baseline_cls is None:
        print(
            f"{'path':10} {'dtype':7} {'M':6} {'K':6} {'N':6} "
            f"{'peak_MiB':10} {'median_ms':10}"
        )

    forward_cases = [
        ("normal", 2048, 4096, 4096, torch.float16, True),
        ("normal", 4096, 4096, 4096, torch.float16, True),
        ("normal", 2048, 4096, 11008, torch.float16, True),
        ("normal", 2048, 4096, 4096, torch.bfloat16, True),
        ("normal", 4096, 4096, 4096, torch.float16, False),
        ("wide", 2048, 4096, 4096, torch.float16, True),
        ("wide", 2048, 4096, 11008, torch.float16, True),
        ("wide", 4096, 4096, 4096, torch.float16, True),
    ]
    for path, rows, in_features, out_features, dtype, has_bias in forward_cases:
        scale_dtype = torch.float32 if path == "wide" else dtype
        bias_dtype = torch.float32 if path == "wide" else dtype
        module = _build_module(
            AwqGEMMLinear, in_features, out_features,
            scale_dtype=scale_dtype, bias_dtype=bias_dtype, has_bias=has_bias,
        )
        x = torch.randn((rows, in_features), device="cuda", dtype=dtype)
        if baseline_cls is None:
            peak = _peak_mib(lambda: module(x))
            median = _median_ms(lambda: module(x), repeats=args.repeats)
            print(
                f"{path:10} {str(dtype)[6:]:7} {rows:6} {in_features:6} "
                f"{out_features:6} {peak:10.2f} {median:10.3f}"
            )
        else:
            baseline = _clone_module(baseline_cls, module)
            with torch.inference_mode():
                result = ab(
                    lambda: baseline(x),
                    lambda: module(x),
                    rounds=args.rounds,
                    iters=args.iters,
                    warmup=3,
                )
            peak_before = _peak_mib(lambda: baseline(x))
            peak_after = _peak_mib(lambda: module(x))
            print(
                format_result(
                    f"{path} {str(dtype)[6:]} M={rows} K={in_features} "
                    f"N={out_features} bias={has_bias}",
                    result,
                ),
                f"peak {peak_before:.2f} -> {peak_after:.2f} MiB",
            )

    backward_cases = [
        (2048, 11008, 4096),
        (2048, 16384, 4096),
        (2048, 4096, 4096),
        (4096, 4096, 4096),
    ]
    for rows, in_features, out_features in backward_cases:
        dtype = torch.float16
        module = _build_module(
            AwqGEMMLinear, in_features, out_features,
            scale_dtype=dtype, bias_dtype=dtype,
        )
        x = torch.randn(
            (rows, in_features), device="cuda", dtype=dtype, requires_grad=True
        )
        grad_output = torch.randn((rows, out_features), device="cuda", dtype=dtype)

        if baseline_cls is None:
            peak = _backward_peak_mib(module, x, grad_output)
            median = _median_ms(
                _backward_timer(module, x, grad_output), repeats=args.repeats
            )
            print(
                f"{'backward':10} {str(dtype)[6:]:7} {rows:6} {in_features:6} "
                f"{out_features:6} {peak:10.2f} {median:10.3f}"
            )
        else:
            baseline = _clone_module(baseline_cls, module)
            baseline_x = x.detach().clone().requires_grad_(True)
            baseline_run = _backward_timer(baseline, baseline_x, grad_output)
            run = _backward_timer(module, x, grad_output)

            result = ab(
                baseline_run,
                run,
                rounds=max(4, args.rounds - 2),
                iters=max(4, args.iters // 2),
                warmup=2,
            )
            peak_before = _backward_peak_mib(baseline, baseline_x, grad_output)
            peak_after = _backward_peak_mib(module, x, grad_output)
            print(
                format_result(
                    f"backward-only M={rows} K={in_features} N={out_features}", result
                ),
                f"peak {peak_before:.2f} -> {peak_after:.2f} MiB",
            )


if __name__ == "__main__":
    main()
