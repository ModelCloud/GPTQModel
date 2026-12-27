# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare resident vector norm inputs through GPT-QModel and Torch dispatch."""

from __future__ import annotations

import argparse
import math
import statistics
import time
from functools import partial

import torch

from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch, try_gpu
from gptqmodel_torch.linalg._gpu_vector_norm import range_safe_vector_norm_rows


CASES = (
    ((32, 4096), torch.float32, -1, 2),
    ((128, 4096), torch.float32, -1, 2),
    ((256, 4096), torch.bfloat16, -1, 2),
    ((128, 8192), torch.float32, -1, 2),
    ((256, 8192), torch.float32, -1, math.inf),
    ((1024, 8192), torch.float32, -1, 2),
    ((1024, 11008), torch.float32, -1, math.inf),
    ((2048, 8192), torch.float16, -1, 2),
    ((2048, 8192), torch.bfloat16, -1, math.inf),
    ((4096, 4096), torch.float32, -1, 2),
    ((4096, 8192), torch.float16, -1, math.inf),
    ((4096, 8192), torch.bfloat16, -1, 2),
    ((2048, 4096), torch.float32, None, 2),
    ((4096, 4096), torch.float32, None, 2),
    ((2048, 4096), torch.bfloat16, None, 2),
    ((4096, 4096), torch.float16, None, 2),
    ((4096, 8192), torch.float16, None, 2),
    ((4096, 8192), torch.bfloat16, None, 2),
)


ROW_COUNTS = (32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 4096)
WIDTHS = (2048, 3072, 4096, 5120, 6144, 8192, 11008, 12288, 14336)


def sweep_rows():
    for width in WIDTHS:
        chunk_rows = ((1 << 20) // width, (2 << 20) // width)
        for rows in sorted(set(ROW_COUNTS).union(chunk_rows)):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for order in (2, math.inf):
                    yield (rows, width), dtype, -1, order


def measure(fn, iterations, repeats):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iterations):
            fn()
    graph.replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    device = []
    wall = []
    for _ in range(repeats):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        device.append(start.elapsed_time(end) * 1000 / iterations)
        start_time = time.perf_counter()
        for _ in range(iterations):
            fn()
        torch.cuda.synchronize()
        wall.append((time.perf_counter() - start_time) * 1e6 / iterations)
    return statistics.median(device), statistics.median(wall)


def sweep_transposed(iterations, repeats):
    print("dtype rows width column_stride torch_wall_us native_wall_us wall_speedup")
    for dtype in (torch.float32, torch.bfloat16):
        for width in (383, 384, 767, 1024, 1536, *WIDTHS, 16383, 16384):
            chunk_rows = ((1 << 20) // width, (2 << 20) // width)
            for rows in sorted({16, 31, 513, 1025, *ROW_COUNTS}.union(chunk_rows)):
                for padding in (0, 5):
                    x = torch.randn((width, rows + 2 * padding), dtype=dtype, device="cuda")
                    operand = x[:, padding : padding + rows].mT
                    reference = partial(torch.linalg.vector_norm, operand, dim=1, dtype=torch.float64)
                    native = partial(range_safe_vector_norm_rows, operand)
                    torch.testing.assert_close(native(), reference(), rtol=1e-6, atol=0)
                    _, torch_wall = measure(reference, iterations, repeats)
                    _, native_wall = measure(native, iterations, repeats)
                    print(
                        f"{str(dtype).removeprefix('torch.')} {rows} {width} {operand.stride(1)} "
                        f"{torch_wall:.2f} {native_wall:.2f} {torch_wall / native_wall:.2f}x",
                        flush=True,
                    )


def sweep_feature_axis(iterations, repeats):
    print("dtype width rows torch_wall_us native_wall_us wall_speedup")
    for dtype in (torch.float16, torch.bfloat16):
        for width in WIDTHS:
            for rows in sorted(set(ROW_COUNTS).union({(1 << 20) // width, (2 << 20) // width})):
                x = torch.randn((width, rows), dtype=dtype, device="cuda")
                kwargs = {"ord": 2, "dim": 0, "dtype": torch.float32}
                native = partial(linalg_dispatch, "vector_norm", x, **kwargs)
                reference = partial(torch.linalg.vector_norm, x, **kwargs)
                if try_gpu("vector_norm", x, **kwargs) is None:
                    continue
                torch.testing.assert_close(native(), reference(), rtol=1e-6, atol=1e-7)
                _, torch_wall = measure(reference, iterations, repeats)
                _, native_wall = measure(native, iterations, repeats)
                print(
                    f"{str(dtype).removeprefix('torch.')} {width} {rows} "
                    f"{torch_wall:.2f} {native_wall:.2f} {torch_wall / native_wall:.2f}x",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=7)
    sweeps = parser.add_mutually_exclusive_group()
    sweeps.add_argument("--sweep-rows", action="store_true", help="Sweep projection and calibration chunk shapes")
    sweeps.add_argument(
        "--sweep-transposed", action="store_true", help="Sweep range-safe norms of padded column-major views"
    )
    sweeps.add_argument("--sweep-feature-axis", action="store_true", help="Sweep FP16/BF16 feature-axis L2 norms")
    args = parser.parse_args()
    if min(args.iterations, args.repeats) < 1:
        parser.error("--iterations and --repeats must be positive")
    print(torch.cuda.get_device_name(), torch.__version__)
    if args.sweep_transposed:
        sweep_transposed(args.iterations, args.repeats)
        return
    if args.sweep_feature_axis:
        sweep_feature_axis(args.iterations, args.repeats)
        return
    print("shape          input          axis     ord  CUDA/HIP events (us)                  dispatched wall (us)")
    cases = sweep_rows() if args.sweep_rows else CASES
    for shape, dtype, dim, ord in cases:
        x = torch.randn(shape, dtype=dtype, device="cuda")
        # GPTQ and CPTC request FP32 for Euclidean norms. EXL3 uses the
        # activation dtype for the absolute maximum before widening the bound.
        kwargs = {"ord": ord, "dim": dim, "keepdim": dim is not None, "dtype": torch.float32 if ord == 2 else None}
        result = try_gpu("vector_norm", x, **kwargs)
        if result is None:
            continue
        native = partial(torch.linalg.vector_norm, x, **kwargs)
        dispatch = partial(linalg_dispatch, "vector_norm", x, **kwargs)
        torch.testing.assert_close(result, native(), rtol=1e-6, atol=1e-6)
        native_device, native_wall = measure(native, args.iterations, args.repeats)
        gpu_device, gpu_wall = measure(dispatch, args.iterations, args.repeats)
        print(
            f"{str(shape):14} {str(dtype):14} {str(dim):>4} {ord:>7}  "
            f"{native_device:7.2f} / {gpu_device:7.2f} = {native_device / gpu_device:5.2f}x     "
            f"{native_wall:7.2f} / {gpu_wall:7.2f} = {native_wall / gpu_wall:5.2f}x",
            flush=True,
        )


if __name__ == "__main__":
    main()
