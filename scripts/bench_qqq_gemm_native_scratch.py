#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure native QQQ GEMM reduce-scratch peak memory and latency.

The baseline arm emulates the pre-fix per-call ``C`` row count
``16 * ceil(M / 16)`` for ``M <= 64``.  The candidate arm uses the shipped
``_reduce_scratch_rows`` bound, which allocates exactly ``M`` rows for
``M <= 64`` and keeps the unchanged ``64 * min(max_par, M // 64)`` bound above.
Both arms run in one process with alternating order through
``scripts/bench_ab.py``.  Peak memory is ``torch.cuda.max_memory_allocated``
delta around one ``QQQLinear.forward`` call.

Usage:
    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=. /root/venv/bin/python \
        scripts/bench_qqq_gemm_native_scratch.py --rounds 6 --iters 20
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


def _legacy_rows(rows: int, max_par: int) -> int:
    if rows <= 0:
        return 0
    if rows <= 64:
        return 16 * ((rows + 15) // 16)
    return 64 * min(max_par, rows // 64)


def _shipped_rows(rows: int, max_par: int) -> int:
    return qqq_module._reduce_scratch_rows(rows, max_par)


def _scratch_allocator(module: QQQLinear, row_fn):
    def allocate(device=None, rows=None):
        if device is None:
            device = module.B.device
        count = module.max_par * 64 if rows is None else row_fn(rows, module.max_par)
        return torch.empty(
            (count, module.out_features),
            dtype=torch.int32,
            device=torch.device(device),
        )

    return allocate


def _build_module(
    in_features: int, out_features: int, dtype: torch.dtype, group_size: int
) -> QQQLinear:
    torch.manual_seed(20261230)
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


def _peak_mib(fn, repeats: int = 2) -> float:
    peak = 0.0
    with torch.inference_mode():
        for _ in range(repeats):
            fn()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            out = fn()
            torch.cuda.synchronize()
            peak = max(peak, (torch.cuda.max_memory_allocated() - baseline) / MIB)
            del out
    return peak


def _run(module: QQQLinear, x: torch.Tensor, allocator):
    module._reduce_scratch = allocator
    return module(x)


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--in-features", type=int, default=4096)
    parser.add_argument("--out-features", type=int, default=14336)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--dtype", choices=tuple(DTYPES), default="bf16")
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 4, 16, 512, 2048])
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    return parser.parse_args()


def main(argv: list[str] | None = None) -> int:
    args = _parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the native QQQ GEMM benchmark")
    if not qqq_runtime_available():
        if not prewarm_qqq_extension():
            raise SystemExit("QQQ native extension could not be loaded")

    dtype = DTYPES[args.dtype]
    module = _build_module(
        args.in_features, args.out_features, dtype, args.group_size
    )
    baseline_alloc = _scratch_allocator(module, _legacy_rows)
    candidate_alloc = _scratch_allocator(module, _shipped_rows)
    print(
        f"shape={args.out_features}x{args.in_features} dtype={args.dtype} "
        f"group_size={args.group_size} max_par={module.max_par} "
        f"GPU={torch.cuda.get_device_name(0)}",
        flush=True,
    )
    for rows in args.rows:
        x = torch.randn(rows, args.in_features, dtype=dtype, device="cuda")
        baseline = functools.partial(_run, module, x, baseline_alloc)
        candidate = functools.partial(_run, module, x, candidate_alloc)

        with torch.inference_mode():
            base_out = baseline()
            cand_out = candidate()
            bitwise = torch.equal(base_out, cand_out)
            peak_before = _peak_mib(baseline)
            peak_after = _peak_mib(candidate)
        result = ab(
            baseline,
            candidate,
            rounds=args.rounds,
            iters=args.iters,
            warmup=args.warmup,
        )
        before_rows = _legacy_rows(rows, module.max_par)
        after_rows = _shipped_rows(rows, module.max_par)
        print(
            f"M={rows:4d} rows {before_rows:4d}->{after_rows:4d} "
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
