#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compare warmed CUDA/HIP Cholesky to PyTorch on the same GPU tensors."""

from __future__ import annotations

import argparse
from statistics import median
from time import perf_counter

import torch

from gptqmodel_torch.linalg._gpu_bridge import load_kernel, supported_device
from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch, try_gpu


def sample(function, iterations):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start = perf_counter()
    begin.record()
    for _ in range(iterations):
        function()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) * 1000 / iterations, (perf_counter() - start) * 1e6 / iterations


def compare(native, custom, iterations):
    for _ in range(8):
        native()
        custom()
    torch.cuda.current_stream().synchronize()
    timings = [[], []]
    for repeat in range(7):
        order = (0, 1) if repeat % 2 == 0 else (1, 0)
        for index in order:
            timings[index].append(sample((native, custom)[index], iterations))
    return [tuple(map(median, zip(*samples))) for samples in timings]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[4, 8, 16, 24, 32, 64, 256, 512, 768, 1024, 1536, 2048])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--upper", action="store_true", help="Read the upper triangle")
    parser.add_argument("--column-major", action="store_true", help="Use a column-major unbatched matrix")
    parser.add_argument("--dispatch", action="store_true", help="Measure only shapes selected by the dispatcher")
    parser.add_argument("--sweep", action="store_true", help="Walk every measured band edge for this GPU")
    parser.add_argument(
        "--batch-sweep",
        action="store_true",
        help="Walk measured batched band edges across batch counts",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("this benchmark requires CUDA or ROCm")
    device = torch.device("cuda", torch.cuda.current_device())
    if not supported_device(torch.empty((), device=device), kernel="cholesky"):
        parser.error("this benchmark requires an RTX 4090, RTX 5090, or Radeon AI PRO R9700")
    from gptqmodel_torch.linalg import _gpu_cholesky as gpu

    if not 1 <= args.batch <= gpu._MAX_BATCH or (args.batch > 1 and max(args.sizes) > 64):
        parser.error(f"batched inputs require batch 2 through {gpu._MAX_BATCH} and sizes up to 64")
    if args.column_major and args.batch > 1:
        parser.error("column-major inputs must be unbatched")
    if args.batch_sweep and args.column_major:
        parser.error("column-major inputs must be unbatched")
    if min(args.sizes) < 1 or max(args.sizes) > 2048:
        parser.error("sizes must be in the range 1 through 2048")

    # Load the native entry point directly so exploratory sizes can be timed
    # alongside the production dispatch envelope.
    kernel = load_kernel("cholesky", device)
    torch.manual_seed(8742)
    print(f"{torch.cuda.get_device_name()}  Torch {torch.__version__}", flush=True)
    print("dtype n batch op torch_gpu_us kernel_gpu_us gpu_speedup wall_speedup factor_error", flush=True)
    if args.sweep or args.batch_sweep:
        target = gpu._device_target(device)
        cases = []
        for dtype in (torch.float32, torch.float64):
            for upper in (False, True):
                if args.batch_sweep:
                    bands = gpu._BATCHED_BANDS.get((target, dtype), ())
                    if bands:
                        sizes = sorted(
                            {1, 8, 16, 24, 32, 33, 40, 48, 56, 64}
                            | {n for low, high, _, _ in bands for n in (low, high)}
                        )
                        element_bytes = 8 if dtype == torch.float64 else 4
                        for batch in (1, 2, 8, 64, 512, 4096, 16384, 32768, 65536):
                            sizes_for_batch = [
                                n for n in sizes if n * n * batch * element_bytes <= 400_000_000
                            ]
                            if sizes_for_batch:
                                cases.append((dtype, upper, sizes_for_batch, batch))
                else:
                    bands = gpu._bands_for(target, dtype, upper)
                    if bands:
                        sizes = sorted({n for low, high in bands for n in (low, (low + high) // 2, high)})
                        cases.append((dtype, upper, sizes, 1))
    else:
        cases = [(dtype, args.upper, args.sizes, args.batch) for dtype in (torch.float32, torch.float64)]
    for dtype, upper, sizes, batch in cases:
        print(f"-- {dtype} upper={upper} batch={batch}", flush=True)
        for n in sizes:
            shape = (n, n) if batch == 1 and not args.batch_sweep else (batch, n, n)
            inputs = torch.randn(shape, dtype=torch.float64, device=device)
            matrix = (inputs @ inputs.mT + torch.eye(n, dtype=torch.float64, device=device) * (n * 0.01)).to(dtype)
            if args.column_major:
                matrix = matrix.mT.contiguous().mT
            output, info = kernel.factor(matrix, upper)
            torch._linalg_check_errors(info, "linalg.cholesky_ex", is_matrix=matrix.ndim == 2)
            sample = matrix if matrix.ndim == 2 or matrix.shape[0] <= 8 else matrix[:8]
            sample_output = output if matrix.ndim == 2 or matrix.shape[0] <= 8 else output[:8]
            oracle = torch.linalg.cholesky(sample.double(), upper=upper)
            factor_error = ((sample_output.double() - oracle).norm() / oracle.norm()).item()
            for check in (False, True):
                name = "cholesky" if check else "cholesky_ex"
                if (args.dispatch or args.sweep or args.batch_sweep) and try_gpu(name, matrix, upper=upper) is None:
                    continue

                def custom():
                    if args.dispatch or args.sweep or args.batch_sweep:
                        return linalg_dispatch(name, matrix, upper=upper)
                    factor, status = kernel.factor(matrix, upper)
                    if check:
                        torch._linalg_check_errors(status, "linalg.cholesky", is_matrix=matrix.ndim == 2)
                        return factor
                    return torch.return_types.linalg_cholesky_ex((factor, status))

                def native():
                    if check:
                        return torch.linalg.cholesky(matrix, upper=upper)
                    return torch.linalg.cholesky_ex(matrix, upper=upper)

                elements = n * n * batch
                iterations = 20 if elements <= 65536 else (10 if elements <= 1048576 else 4)
                (torch_gpu, torch_wall), (kernel_gpu, kernel_wall) = compare(native, custom, iterations)
                print(
                    f"{str(dtype).removeprefix('torch.')} {n} {batch} {name} "
                    f"{torch_gpu:.2f} {kernel_gpu:.2f} {torch_gpu / kernel_gpu:.2f}x "
                    f"{torch_wall / kernel_wall:.2f}x {factor_error:.2e}",
                    flush=True,
                )

if __name__ == "__main__":
    main()
