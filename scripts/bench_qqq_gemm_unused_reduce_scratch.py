#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure QQQ native GEMM scratch when `global_reduce` is unreachable.

The baseline arm emulates the pre-fix allocator: every forward allocates the
full live-row `C` buffer (`M x N` INT32 for `M <= 64`, and
`64 * min(max_par, M // 64) x N` above).  The candidate arm uses the shipped
`_reduce_scratch`, which allocates one placeholder row when every launch gives
each threadblock whole output-column slices.  Both arms run in one process
with alternating order through `scripts/bench_ab.py`.  Peak memory is the
`torch.cuda.max_memory_allocated` delta around one `QQQLinear.forward`.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. \
        /root/venv/bin/python scripts/bench_qqq_gemm_unused_reduce_scratch.py \
        --rounds 6 --iters 20
"""

from __future__ import annotations

import argparse
import functools
import sys
from pathlib import Path

import torch

from gptqmodel.nn_modules.qlinear import qqq as qqq_module
from gptqmodel.nn_modules.qlinear.qqq import QQQLinear
from gptqmodel.utils.qqq import prewarm_qqq_extension, qqq_runtime_available


try:
    from scripts.bench_ab import ab
except ImportError:  # direct invocation without PYTHONPATH=.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab


MIB = 1024 * 1024
DTYPES = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}


def _build_module(
    in_features: int,
    out_features: int,
    dtype: torch.dtype,
    group_size: int,
) -> QQQLinear:
    torch.manual_seed(20261231)
    linear = torch.nn.Linear(in_features, out_features, bias=False, dtype=dtype)
    with torch.no_grad():
        linear.weight.normal_(0, 0.02)
    module = QQQLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
    )
    groups = 1 if group_size == -1 else in_features // group_size
    scales = torch.rand((out_features, groups), dtype=torch.float16) * 0.02 + 0.01
    if group_size == -1:
        module.pack(linear, scales)
    else:
        channels = torch.rand(out_features, dtype=torch.float32) * 0.001 + 0.001
        module.pack(linear, scales, channels)
    module.post_init()
    return module.cuda().eval()


def _full_rows_allocator(module: QQQLinear):
    """The pre-fix allocator: always allocate `_reduce_scratch_rows` rows."""

    def allocate(device=None, rows=None):
        if device is None:
            device = module.B.device
        return qqq_module._allocate_reduce_scratch(device, module.out_features, module.max_par, rows=rows)

    return allocate


def _peak_mib(module: QQQLinear, x: torch.Tensor, repeats: int = 2) -> float:
    peak = 0.0
    with torch.inference_mode():
        for _ in range(repeats):
            module(x)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            out = module(x)
            torch.cuda.synchronize()
            peak = max(peak, (torch.cuda.max_memory_allocated() - baseline) / MIB)
            del out
    return peak


def _parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=14336)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="bf16")
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 4, 16, 512, 1024, 2048, 8192])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the native QQQ GEMM benchmark")
    if not qqq_runtime_available():
        if not prewarm_qqq_extension():
            raise SystemExit("QQQ native extension could not be loaded")

    dtype = DTYPES[args.dtype]
    module = _build_module(args.in_features, args.out_features, dtype, args.group_size)
    baseline_alloc = _full_rows_allocator(module)
    shipped_reduce_scratch = module._reduce_scratch

    def candidate_alloc(device=None, rows=None):
        return shipped_reduce_scratch(device, rows=rows)

    def baseline_call(x):
        module._reduce_scratch = baseline_alloc
        return module(x)

    def candidate_call(x):
        module._reduce_scratch = candidate_alloc
        return module(x)

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    group_size = -1 if args.group_size == args.in_features or args.group_size == -1 else args.group_size
    print(
        f"shape={args.out_features}x{args.in_features} dtype={args.dtype} "
        f"group_size={args.group_size} max_par={module.max_par} "
        f"GPU={torch.cuda.get_device_name(0)} sms={sms}",
        flush=True,
    )
    for rows in args.rows:
        x = torch.randn(rows, args.in_features, dtype=dtype, device="cuda")
        baseline = functools.partial(baseline_call, x)
        candidate = functools.partial(candidate_call, x)

        uses_global_reduce = qqq_module._qqq_uses_global_reduce(
            rows,
            args.in_features,
            args.out_features,
            group_size,
            module.max_par,
            sms,
        )
        before_rows = qqq_module._reduce_scratch_rows(rows, module.max_par)
        after_rows = candidate_alloc(x.device, rows=rows).shape[0]

        with torch.inference_mode():
            base_out = baseline()
            cand_out = candidate()
            bitwise = torch.equal(base_out, cand_out)
            module._reduce_scratch = baseline_alloc
            peak_before = _peak_mib(module, x)
            module._reduce_scratch = candidate_alloc
            peak_after = _peak_mib(module, x)
        result = ab(
            baseline,
            candidate,
            rounds=args.rounds,
            iters=args.iters,
            warmup=args.warmup,
        )
        print(
            f"M={rows:5d} C rows {before_rows:4d}->{after_rows:4d} "
            f"reduce={uses_global_reduce} "
            f"peak {peak_before:7.3f}->{peak_after:7.3f} MiB "
            f"median {result.baseline.median:.4f}->{result.candidate.median:.4f} ms "
            f"ratio {result.speedup:.3f} noise {result.noise_floor:.2f} "
            f"{result.verdict()} bitwise={bitwise}",
            flush=True,
        )
        del x, base_out, cand_out
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
