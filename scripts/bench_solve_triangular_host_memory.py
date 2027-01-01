#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare host FP64 triangular-solve scratch before and after in one process.

The baseline arm reproduces the pre-change ``_solve_batched_host`` staging
(torch contiguous operand and ``to_torch`` export held beside the MLX operands).
The candidate arm calls the installed production helper.  Both arms run
through ``scripts/bench_ab.py`` with alternating order, and peak memory is
measured with an MLX peak counter plus a Torch dispatch-mode live-bytes probe.

Representative CPTC YAQA shapes are CPU-only, so small-M decode and large-M
prefill regimes do not apply; widths 768, 2048 and 4096 cover the measured
feedback calls.
"""

from __future__ import annotations

import argparse
import os
import sys
import weakref
from functools import partial
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode


try:
    from scripts.bench_ab import ab, format_result
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts.bench_ab import ab, format_result

from gptqmodel_torch.linalg.solve_triangular import (
    _blocked_rows_contiguous,
    _solve_batched_host,
)
from gptqmodel_torch.mlx_bridge import to_mx_many, to_torch
from tests.test_metal_solve_triangular import qa_feedback_layout


def _mx():
    import mlx.core as mx

    return mx


def legacy_solve_batched_host(A: torch.Tensor, B: torch.Tensor, *, upper: bool) -> torch.Tensor:
    """The pre-change staging: both torch operands stay live through export."""

    mx = _mx()
    (a, b), _backing = to_mx_many((A, _blocked_rows_contiguous(B)))
    with mx.stream(mx.cpu):
        solution = mx.linalg.solve_triangular(a, b, upper=upper)
        mx.eval(solution)
    return to_torch(solution, like=B)


def candidate_solve_batched_host(A: torch.Tensor, B: torch.Tensor, *, upper: bool) -> torch.Tensor:
    return _solve_batched_host(A, B, upper=upper)


class _CombinedProbe(TorchDispatchMode):
    """Track live torch bytes and their overlap with live MLX bytes."""

    def __init__(self, *, ignore=(), mlx_baseline: int = 0):
        super().__init__()
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }
        self._refs = {}
        self._mlx = _mx()
        self._mlx_baseline = mlx_baseline
        self.torch_peak = 0
        self.combined_peak = 0

    def _clean(self) -> None:
        for pointer in [key for key, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[pointer]

    def _live(self) -> int:
        self._clean()
        return sum(size for _, size in self._refs.values())

    def _sample(self) -> None:
        torch_live = self._live()
        self.torch_peak = max(self.torch_peak, torch_live)
        mlx_live = max(0, self._mlx.get_active_memory() - self._mlx_baseline)
        self.combined_peak = max(self.combined_peak, torch_live + mlx_live)

    def _track(self, result) -> None:
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            pointer = storage.data_ptr()
            if pointer in self._refs or pointer in self._ignore:
                continue
            self._refs[pointer] = (weakref.ref(storage), storage.nbytes())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        self._sample()
        return result


def measure_peak(fn, a, b) -> tuple[int, int, int]:
    mx = _mx()
    mx.reset_peak_memory()
    baseline = mx.get_active_memory()
    with _CombinedProbe(ignore=(a, b), mlx_baseline=baseline) as probe:
        result = fn(a, b, upper=True)
    del result
    return mx.get_peak_memory() - baseline, probe.torch_peak, probe.combined_peak


def parse_shapes(text: str) -> list[tuple[int, int]]:
    shapes = []
    for item in text.split(","):
        width, tile = item.strip().split(":")
        shapes.append((int(width), int(tile)))
    return shapes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shapes", default="768:16,2048:16,2048:8,4096:16")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--iters", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()

    mx = _mx()
    print(
        f"host={os.uname().nodename} cpus={os.cpu_count()} "
        f"mlx={mx.__version__} torch={torch.__version__} "
        f"loadavg={os.getloadavg()}",
        flush=True,
    )
    print(
        "width tile B_MiB | mlx_base mlx_cand | torch_base torch_cand | "
        "combined_base combined_cand | median_ms_base median_ms_cand speedup verdict bitwise",
        flush=True,
    )
    for width, tile in parse_shapes(args.shapes):
        a, b = qa_feedback_layout(width, tile)
        batch, n, k = b.shape
        b_bytes = b.numel() * b.element_size()
        legacy_solve_batched_host(a, b, upper=True)
        candidate_solve_batched_host(a, b, upper=True)

        legacy_mlx, legacy_torch, legacy_combined = measure_peak(legacy_solve_batched_host, a, b)
        cand_mlx, cand_torch, cand_combined = measure_peak(candidate_solve_batched_host, a, b)

        legacy_out = legacy_solve_batched_host(a, b, upper=True)
        cand_out = candidate_solve_batched_host(a, b, upper=True)
        bitwise = torch.equal(legacy_out, cand_out)
        del legacy_out, cand_out

        result = ab(
            partial(legacy_solve_batched_host, a, b, upper=True),
            partial(candidate_solve_batched_host, a, b, upper=True),
            rounds=args.rounds,
            iters=args.iters,
            warmup=args.warmup,
            warm_gpu_seconds=0,
            sync=lambda: None,
        )
        print(
            f"{width:5d} {tile:4d} {b_bytes / 2**20:7.1f} | "
            f"{legacy_mlx / 2**20:8.1f} {cand_mlx / 2**20:8.1f} | "
            f"{legacy_torch / 2**20:10.1f} {cand_torch / 2**20:10.1f} | "
            f"{legacy_combined / 2**20:13.1f} {cand_combined / 2**20:13.1f} | "
            f"{result.baseline.median:9.1f} {result.candidate.median:9.1f} "
            f"{result.speedup:7.3f}x {result.verdict():13s} {bitwise}",
            flush=True,
        )
        print("  " + format_result(f"w={width} tile={tile} batch={batch} n={n} k={k}", result), flush=True)
        del a, b


if __name__ == "__main__":
    main()
