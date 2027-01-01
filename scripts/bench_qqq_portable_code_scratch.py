#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure QQQ portable prefill activation-code scratch and latency.

The baseline arm reproduces the pre-change full-row fused forward in the same
process; the candidate arm is ``QQQTorchLinear.forward`` with bounded row
chunks.  CUDA peaks are ``torch.cuda.max_memory_allocated`` deltas above the
caller's input, and latency uses the alternating protocol in
``scripts/bench_ab.py``.

Usage:
    PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_qqq_portable_code_scratch.py --out-features 4096
    PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_qqq_portable_code_scratch.py --out-features 14336
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn


try:
    from scripts.bench_ab import ab, format_result
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result

from gptqmodel.nn_modules.qlinear._adapter_output import finish_adapter
from gptqmodel.nn_modules.qlinear.qqq import QQQTorchLinear


MIB = 1024 * 1024
_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}


def _build_module(
    in_features: int,
    out_features: int,
    group_size: int,
    dtype: torch.dtype,
) -> QQQTorchLinear:
    torch.manual_seed(20261231)
    linear = nn.Linear(in_features, out_features, bias=False, dtype=dtype)
    with torch.no_grad():
        linear.weight.normal_(0, 0.05)
    module = QQQTorchLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=False,
    )
    if group_size == -1:
        scales = torch.rand(out_features, 1, dtype=torch.float16) * 0.02 + 0.005
        module.pack(linear, scales)
    else:
        groups = in_features // group_size
        scales = torch.rand(out_features, groups, dtype=torch.float16) * 0.02 + 0.005
        s_extra = torch.rand(out_features, dtype=torch.float32) * 0.002 + 0.001
        module.pack(linear, scales, s_extra)
    module.post_init()
    return module.to(device="cuda").eval()


def _full_forward(module: QQQTorchLinear, x: torch.Tensor) -> torch.Tensor:
    """The pre-change fused forward, quantizing the whole activation plane."""

    rows = module.input_rows(x)
    if rows == 0 or module.out_features == 0:
        if rows != 0 and not x.is_floating_point():
            raise ValueError("QQQ activation quantization requires a floating tensor")
        return module.empty_linear_output(x, operands=(getattr(module, "s_channel", None), module.bias))
    out_shape = x.shape[:-1] + (module.out_features,)
    quant_a, s1 = module.dynamic_quant(x)
    if quant_a.shape != (rows, x.shape[-1]):
        quant_a = quant_a.reshape(rows, x.shape[-1])
    if s1.shape != (rows, 1):
        s1 = s1.reshape(rows, 1)
    if not module._can_use_gpu_qqq_gemm(x, quant_a, s1, rows):
        raise RuntimeError("benchmark requires the fused portable QQQ GEMM")
    out = module._gpu_qqq_forward(quant_a, s1, x.dtype)
    A_flat = x.reshape(rows, x.shape[-1]) if module.adapter is not None else None
    return finish_adapter(A_flat, out.reshape(out_shape), module.adapter)


def _peak_mib(fn) -> float:
    fn()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del out
    return peak / MIB


def _measure(args) -> None:
    dtype = _DTYPES[args.dtype]
    group_size = args.group_size
    module = _build_module(args.in_features, args.out_features, group_size, dtype)
    print(
        f"in_features={args.in_features} out_features={args.out_features} "
        f"group_size={group_size} dtype={args.dtype} torch={torch.__version__} "
        f"rounds={args.rounds} iters={args.iters}"
    )
    with torch.inference_mode():
        module(torch.randn(1, args.in_features, dtype=dtype, device="cuda"))
        for rows in args.rows:
            activation = torch.randn(rows, args.in_features, dtype=dtype, device="cuda")
            baseline_out = _full_forward(module, activation)
            candidate_out = module(activation)
            if not torch.equal(candidate_out, baseline_out):
                raise RuntimeError(f"chunked output differs from the full-row path at rows={rows}")
            del baseline_out, candidate_out

            baseline_peak = _peak_mib(lambda: _full_forward(module, activation))
            candidate_peak = _peak_mib(lambda: module(activation))
            result = ab(
                lambda: _full_forward(module, activation),
                lambda: module(activation),
                rounds=args.rounds,
                iters=args.iters,
                warm_gpu_seconds=args.warm_gpu,
            )
            print(
                f"rows={rows:5d} peak {baseline_peak:7.2f} -> "
                f"{candidate_peak:7.2f} MiB "
                f"({candidate_peak - baseline_peak:+6.2f})  " + format_result("ab", result)
            )
            torch.cuda.empty_cache()


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=4096)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--dtype", choices=tuple(_DTYPES), default="bf16")
    parser.add_argument(
        "--rows",
        type=int,
        nargs="+",
        default=(1, 16, 512, 2048, 4096, 8192),
    )
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--iters", type=int, default=8)
    parser.add_argument("--warm-gpu", type=float, default=0.2)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("QQQ fused portable benchmark requires CUDA.")
    _measure(args)
