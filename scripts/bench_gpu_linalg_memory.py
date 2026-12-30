# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure peak VRAM and latency for native CUDA/HIP linear algebra kernels."""

from __future__ import annotations

import argparse
import statistics
from collections.abc import Callable

import torch

from gptqmodel_torch.linalg import _gpu_svd
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch


def peak_bytes(call: Callable[[], object]) -> int:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = call()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del result
    torch.cuda.synchronize()
    return peak


def median_ms(call: Callable[[], object], repetitions: int) -> float:
    for _ in range(2):
        result = call()
        del result
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(repetitions)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(repetitions)]
    for index in range(repetitions):
        starts[index].record()
        result = call()
        ends[index].record()
        del result
    torch.cuda.synchronize()
    return statistics.median(start.elapsed_time(end) for start, end in zip(starts, ends))


def parse_shape(text: str) -> tuple[int, ...]:
    shape = tuple(int(part) for part in text.lower().split("x"))
    if len(shape) not in (2, 3, 4) or any(dimension <= 0 for dimension in shape):
        raise argparse.ArgumentTypeError(f"invalid matrix shape: {text}")
    return shape


def bench_cholesky(order: int, dtype: torch.dtype, repetitions: int, out_mode: str = "none") -> None:
    torch.manual_seed(0)
    source = torch.randn(order, order, dtype=dtype, device="cuda").tril()
    source.mul_(0.01)
    source.diagonal().fill_(1.0)
    source = source.contiguous()
    warm = source.clone()
    linalg_dispatch("cholesky_inverse", warm)
    torch.cuda.synchronize()

    if out_mode == "prealloc":
        output = torch.empty_like(source)
    else:
        output = None
    work = source.clone() if out_mode == "alias" else source

    def call():
        if out_mode == "alias":
            return linalg_dispatch("cholesky_inverse", work, out=work)
        return linalg_dispatch("cholesky_inverse", source, out=output)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = call()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del result
    torch.cuda.synchronize()

    for _ in range(2):
        if out_mode == "alias":
            work.copy_(source)
        result = call()
        del result
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(repetitions)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(repetitions)]
    for index in range(repetitions):
        if out_mode == "alias":
            work.copy_(source)
        starts[index].record()
        result = call()
        ends[index].record()
        del result
    torch.cuda.synchronize()
    elapsed = statistics.median(start.elapsed_time(end) for start, end in zip(starts, ends))
    print(
        f"cholesky_inverse order={order} dtype={dtype} out_mode={out_mode} "
        f"peak_mib={peak / (1 << 20):.2f} median_ms={elapsed:.3f}",
        flush=True,
    )


def bench_svd(shape: tuple[int, ...], repetitions: int) -> None:
    torch.manual_seed(0)
    matrix = torch.randn(shape, device="cuda")
    assert _gpu_svd.svd_supported(matrix, full_matrices=False), f"unsupported SVD shape {shape}"

    def call():
        return _gpu_svd.svd(matrix, full_matrices=False)

    peak = peak_bytes(call)
    elapsed = median_ms(call, repetitions)
    print(
        f"svd shape={shape} peak_mib={peak / (1 << 20):.2f} median_ms={elapsed:.3f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", choices=("cholesky_inverse", "svd", "all"), default="all")
    parser.add_argument("--orders", type=int, nargs="+", default=[2048, 4096, 8192])
    parser.add_argument("--shapes", type=parse_shape, nargs="+", default=[
        (32, 128, 128),
        (1024, 128, 128),
        (2048, 128, 128),
        (2048, 128, 64),
        (2048, 96, 96),
    ])
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--out-mode", choices=("none", "prealloc", "alias"), default="none",
                        help="cholesky_inverse output storage: fresh, preallocated, or alias of the factor")
    parser.add_argument("--reps", type=int, default=5)
    args = parser.parse_args()
    dtype = getattr(torch, args.dtype)
    print(f"device={torch.cuda.get_device_name()} torch={torch.__version__}", flush=True)
    if args.op in ("cholesky_inverse", "all"):
        for order in args.orders:
            bench_cholesky(order, dtype, args.reps, args.out_mode)
    if args.op in ("svd", "all"):
        for shape in args.shapes:
            bench_svd(shape, args.reps)


if __name__ == "__main__":
    main()
