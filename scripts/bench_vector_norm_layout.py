#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Peak-memory and latency A/B for the non-contiguous vector_norm fallbacks.

Every case in this harness is a 2-D input whose base-commit dispatch fell
through to ``torch.linalg.vector_norm``: an explicit low-precision output
dtype, a transposed last-axis reduction, a transposed FP64 feature-axis
reduction, a transposed low-precision global reduction, or a row-sliced view.
The candidate arm runs the bounded fallback in
``gptqmodel_torch.linalg._gpu_vector_norm``.  Both arms run in one process with
the same kernel extension loaded.
"""

from __future__ import annotations

import argparse
from functools import partial

import torch
from bench_ab import ab, format_result

from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch, try_gpu


#: ``(name, input dtype, builder, order, dim, output dtype)``
_CASES = (
    ("explicit_fp16_feature", torch.float16, "contiguous", 1, 0, torch.float16),
    ("explicit_bf16_feature", torch.bfloat16, "contiguous", 1, 0, torch.bfloat16),
    ("transposed_last_none", torch.float16, "transposed", 1, 1, None),
    ("transposed_last_fp32_none", torch.float32, "transposed", 1, 1, None),
    ("transposed_last_f64", torch.float16, "transposed", 1, 1, torch.float64),
    ("transposed_last_fp64_none", torch.float64, "transposed", 1, 1, None),
    ("transposed_feature_f64_tiled", torch.float16, "transposed", 1, 0, torch.float64),
    ("transposed_feature_f64_native", torch.float16, "transposed", 2, 0, torch.float64),
    ("transposed_global_f64_chunked", torch.float16, "transposed", 1, None, torch.float64),
    ("transposed_global_f64_native", torch.float16, "transposed", 2, None, torch.float64),
    ("slice_last_f64", torch.float16, "slice", 2, 1, torch.float64),
    ("slice_feature_f64", torch.float16, "slice", 1, 0, torch.float64),
    ("slice_global_f64", torch.float16, "slice", 1, None, torch.float64),
)


def _tolerance(dtype: torch.dtype) -> float:
    if dtype == torch.float64:
        return 1e-9
    if dtype == torch.float32:
        return 1e-5
    return 2e-2


def _make_input(dtype: torch.dtype, layout: str) -> torch.Tensor:
    rows, width = 4096, 8192
    if layout == "contiguous":
        return torch.randn((rows, width), device="cuda", dtype=dtype)
    if layout == "transposed":
        return torch.randn((width, rows), device="cuda", dtype=dtype).T
    backing = torch.randn((rows * 2, width), device="cuda", dtype=dtype)
    return backing[::2]


def _legacy_call(x, order, dim, dtype):
    result = try_gpu("vector_norm", x, ord=order, dim=dim, dtype=dtype)
    if result is not None:
        return result
    return torch.linalg.vector_norm(x, ord=order, dim=dim, dtype=dtype)


def _peak_bytes(call) -> int:
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = call()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del result
    torch.cuda.synchronize()
    return peak


def _bench_memory(repetitions: int) -> None:
    print(f"device={torch.cuda.get_device_name()} torch={torch.__version__}", flush=True)
    for name, dtype, layout, order, dim, out_dtype in _CASES:
        x = _make_input(dtype, layout)
        legacy = partial(_legacy_call, x, order, dim, out_dtype)
        candidate = partial(linalg_dispatch, "vector_norm", x, ord=order, dim=dim, dtype=out_dtype)
        legacy_peak = _peak_bytes(legacy)
        candidate_peak = _peak_bytes(candidate)
        legacy_result = legacy()
        candidate_result = candidate()
        torch.testing.assert_close(
            candidate_result.float(),
            legacy_result.float(),
            rtol=_tolerance(candidate_result.dtype),
            atol=0,
            equal_nan=True,
        )
        print(
            f"vnorm_layout_mem {name:32s} legacy={legacy_peak / (1 << 20):7.2f} MiB "
            f"candidate={candidate_peak / (1 << 20):7.2f} MiB",
            flush=True,
        )
        del x, legacy_result, candidate_result
        torch.cuda.empty_cache()


def _bench_ab(rounds: int, iters: int) -> None:
    print(f"device={torch.cuda.get_device_name()} torch={torch.__version__}", flush=True)
    for name, dtype, layout, order, dim, out_dtype in _CASES:
        x = _make_input(dtype, layout)
        legacy = partial(_legacy_call, x, order, dim, out_dtype)
        candidate = partial(linalg_dispatch, "vector_norm", x, ord=order, dim=dim, dtype=out_dtype)
        result = ab(legacy, candidate, rounds=rounds, iters=iters, warmup=5, warm_gpu_seconds=0.5)
        print(f"vnorm_layout_ab {name:32s} {format_result('legacy->dispatch', result)}", flush=True)
        del x
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("memory", "ab"))
    parser.add_argument("--reps", type=int, default=5, help="unused compatibility flag")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()
    if args.mode == "memory":
        _bench_memory(args.reps)
    else:
        _bench_ab(args.rounds, args.iters)


if __name__ == "__main__":
    main()
