#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure native linalg scratch, peak memory and alternating latency A/B.

Covers the vector-norm fallback widening/global chunk scratch and the shared-LU
substitution stack.  The legacy callables reproduce the base-commit paths in
the same process; pass ``--legacy-lu-module`` with a base-build LU extension
to time the old substitution against the new one.
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import shutil
import subprocess
from functools import partial
from pathlib import Path

import torch
from bench_ab import ab, format_result

from gptqmodel_torch.linalg._gpu_bridge import load_kernel
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch


_NORM_TILE_ELEMENTS = 4 << 20


def peak_bytes(call) -> int:
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = call()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del result
    return peak


def legacy_feature_norm(x, order, dtype):
    """Base feature-axis fallback: native only for L2, Torch otherwise."""
    if float(order) == 2.0 and dtype in (None, torch.float32):
        kernel = load_kernel("vector_norm", x.device)
        result = kernel.feature_norm(x, False, 2.0, torch.float32)
        return result.to(x.dtype) if dtype is None else result
    return torch.linalg.vector_norm(x, ord=order, dim=0, dtype=dtype)


def legacy_global_norm(x, order):
    """Base FP64 global chunk fallback, including the double-live FP64 plane."""
    flat = x.reshape(-1)
    total = flat.numel()
    tile = _NORM_TILE_ELEMENTS
    order_value = float(order)
    if order_value == 0.0:
        accumulator = torch.zeros((), dtype=torch.float64, device=x.device)
        for start in range(0, total, tile):
            chunk = flat[start : start + tile]
            accumulator = accumulator + chunk.ne(0).sum().to(torch.float64)
        return accumulator
    accumulator = torch.zeros((), dtype=torch.float64, device=x.device)
    for start in range(0, total, tile):
        wide = flat[start : start + tile].to(torch.float64)
        wide.abs_()
        if order_value == 3.0:
            wide.pow_(order_value)
        accumulator = accumulator + wide.sum()
    return accumulator.pow(1.0 / order_value) if order_value == 3.0 else accumulator


def load_legacy_lu(path: str | None):
    if not path:
        return None
    module_name = Path(path).stem
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load legacy LU module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resource_summary(extension_file: str) -> None:
    cuobjdump = shutil.which("cuobjdump")
    if cuobjdump is None:
        from torch.utils.cpp_extension import CUDA_HOME

        if CUDA_HOME:
            candidate = Path(CUDA_HOME) / "bin" / "cuobjdump"
            if candidate.is_file():
                cuobjdump = str(candidate)
    if cuobjdump is None:
        print("resources: cuobjdump unavailable", flush=True)
        return
    output = subprocess.run(
        [cuobjdump, "--dump-resource-usage", extension_file],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    for index, line in enumerate(output):
        if (
            line.lstrip().startswith("Function")
            and "cutlass_lu_solve_kernel" in line
            and ("ELb0EEEv" in line or "ELb1EEEv" in line)
        ):
            registers = "register" if "ELb1EEEv" in line else "shared"
            stack = next(
                (token for token in output[index + 1].split() if token.startswith("STACK:")),
                "STACK:?",
            )
            print(f"resources lu_solve_kernel path={registers} {stack}", flush=True)


def bench_vector_norm(rounds: int, iters: int) -> None:
    print(f"device={torch.cuda.get_device_name()}", flush=True)
    feature_cases = (
        (torch.float16, 1, None),
        (torch.float16, 1, torch.float32),
        (torch.float16, 3, torch.float32),
        (torch.bfloat16, 0, torch.float32),
        (torch.bfloat16, math.inf, torch.float32),
    )
    for dtype, order, requested in feature_cases:
        x = torch.randn((4096, 8192), device="cuda", dtype=dtype)
        legacy = partial(legacy_feature_norm, x, order, requested)
        candidate = partial(
            linalg_dispatch, "vector_norm", x, ord=order, dim=0, dtype=requested
        )
        before_peak = peak_bytes(legacy)
        after_peak = peak_bytes(candidate)
        result = ab(legacy, candidate, rounds=rounds, iters=iters, warmup=5, warm_gpu_seconds=0.5)
        print(
            f"vnorm_feature dtype={dtype} ord={order} out={requested} "
            f"peak={before_peak / (1 << 20):.2f}->{after_peak / (1 << 20):.2f}MiB "
            f"{format_result('legacy->candidate', result)}",
            flush=True,
        )
        del x
        torch.cuda.empty_cache()
    x = torch.randn((4096, 4096), device="cuda", dtype=torch.float16)
    for order in (0, 1, 3):
        legacy = partial(legacy_global_norm, x, order)
        candidate = partial(
            linalg_dispatch, "vector_norm", x, ord=order, dim=None, dtype=torch.float64
        )
        before_peak = peak_bytes(legacy)
        after_peak = peak_bytes(candidate)
        result = ab(legacy, candidate, rounds=rounds, iters=iters, warmup=5, warm_gpu_seconds=0.5)
        print(
            f"vnorm_global dtype={x.dtype} ord={order} "
            f"peak={before_peak / (1 << 20):.2f}->{after_peak / (1 << 20):.2f}MiB "
            f"{format_result('legacy->candidate', result)}",
            flush=True,
        )


def bench_lu(legacy_module, rounds: int, iters: int) -> None:
    current = load_kernel("lu", torch.device("cuda", 0))
    resource_summary(current.__file__)
    if legacy_module is None:
        return
    cases = (
        (torch.float32, "inv", 24, 32768, 1),
        (torch.float64, "inv", 16, 32768, 1),
        (torch.float64, "inv", 24, 32768, 1),
        (torch.float64, "solve", 16, 32768, 8),
        (torch.float64, "solve", 24, 512, 32),
    )
    for dtype, kind, n, batch, columns in cases:
        matrix = torch.randn((batch, n, n), device="cuda", dtype=dtype)
        matrix = matrix / matrix.abs().sum(-1, keepdim=True).clamp_min(1) + torch.eye(
            n, device="cuda", dtype=dtype
        )
        if kind == "inv":
            legacy = partial(legacy_module.inv_ex, matrix)
            candidate = partial(current.inv_ex, matrix)
            label = f"inv n={n} batch={batch}"
        else:
            rhs = torch.randn((batch, n, columns), device="cuda", dtype=dtype)
            legacy = partial(legacy_module.solve_ex, matrix, rhs)
            candidate = partial(current.solve_ex, matrix, rhs)
            label = f"solve n={n} columns={columns} batch={batch}"
        result = ab(legacy, candidate, rounds=rounds, iters=iters, warmup=5, warm_gpu_seconds=0.5)
        print(
            f"lu dtype={dtype} {label} {format_result('legacy->candidate', result)}",
            flush=True,
        )
        del matrix
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--legacy-lu-module", default=None)
    args = parser.parse_args()
    bench_vector_norm(args.rounds, args.iters)
    bench_lu(load_legacy_lu(args.legacy_lu_module), args.rounds, args.iters)


if __name__ == "__main__":
    main()
