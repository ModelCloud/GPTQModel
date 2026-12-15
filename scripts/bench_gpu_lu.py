# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Sweep warmed GPU LU solve and inverse latency through GPT-QModel and PyTorch."""

from argparse import ArgumentParser
from statistics import median
from time import perf_counter

import torch

from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch
from gptqmodel_torch.linalg._gpu_lu import inv_ex_supported, solve_ex_supported


def measure(calls, repeats):
    samples = [[], []]
    for fn in calls:
        for _ in range(8):
            fn()
    torch.cuda.synchronize()
    for trial in range(7):
        for index in (trial % 2, 1 - trial % 2):
            fn = calls[index]
            start = perf_counter()
            for _ in range(repeats):
                fn()
            torch.cuda.synchronize()
            samples[index].append((perf_counter() - start) * 1e6 / repeats)
    return [median(values) for values in samples]


def sweep_inverse(repeats):
    for dtype in (torch.float32, torch.float64):
        for n in (4, 8, 12, 14, 16, 20, 24, 28, 32):
            for batch in (3, 17, 64, 128, 256, 512):
                # An EXL3 diagonal view has one full Hessian row between
                # adjacent rows of a block.
                storage = torch.empty((n, batch, n), device="cuda", dtype=dtype)
                blocks = storage.transpose(0, 1)
                if not inv_ex_supported(blocks):
                    continue
                matrix = (torch.randn_like(blocks) * .035).tril()
                matrix.diagonal(dim1=-2, dim2=-1).add_(1.5)
                blocks.copy_(matrix)
                reference = torch.linalg.inv(matrix.double())
                inverse, info = linalg_dispatch("inv_ex", blocks)
                error = ((inverse.double() - reference).norm() / reference.norm()).item()
                assert error < 1e-6 and not info.any()
                for name in ("inv", "inv_ex"):
                    torch_op = getattr(torch.linalg, name)
                    baseline, native = measure((lambda: torch_op(blocks), lambda: linalg_dispatch(name, blocks)), repeats)
                    print(f"{dtype} {n} {batch} strided {name} 0 {baseline:.2f} {native:.2f} "
                          f"{baseline / native:.3f}x {error:.2e}", flush=True)


def sweep_batches(repeats):
    small_orders = (1, 2, 4, 8, 9, 12, 16, 17, 20, 22, 24, 25, 28, 31, 32)
    small_batches = (1, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)
    wide_orders = (33, 40, 48, 56, 64)
    wide_batches = (1, 2, 64, 256, 512, 1024, 8192)
    shapes = [(n, small_batches) for n in small_orders]
    shapes += [(n, wide_batches) for n in wide_orders]
    for dtype in (torch.float32, torch.float64):
        for n, batches in shapes:
            for batch in batches:
                matrix = torch.randn((batch, n, n), device="cuda", dtype=dtype) * .035
                matrix.diagonal(dim1=-2, dim2=-1).add_(1.5)
                matrix = matrix.roll(1, dims=-2)
                elements = batch * n * n
                calls = max(1, min(repeats, int(10_000_000 / elements)))
                rhs = torch.randn((batch, n, 1), device="cuda", dtype=dtype)
                if solve_ex_supported(matrix, rhs):
                    expected = torch.linalg.solve(matrix.double(), rhs.double())
                    result = linalg_dispatch("solve_ex", matrix, rhs)
                    error = ((result.result.double() - expected).norm() / expected.norm()).item()
                    assert error < 1e-6 and not result.info.any()
                    baseline, native = measure(
                        (lambda: torch.linalg.solve(matrix, rhs), lambda: linalg_dispatch("solve", matrix, rhs)),
                        calls,
                    )
                    print(f"{dtype} {n} {batch} C solve 1 {baseline:.2f} {native:.2f} "
                          f"{baseline / native:.3f}x {error:.2e}", flush=True)
                if inv_ex_supported(matrix):
                    expected = torch.linalg.inv(matrix.double())
                    result = linalg_dispatch("inv_ex", matrix)
                    error = ((result.inverse.double() - expected).norm() / expected.norm()).item()
                    assert error < 1e-6 and not result.info.any()
                    baseline, native = measure(
                        (lambda: torch.linalg.inv(matrix), lambda: linalg_dispatch("inv", matrix)),
                        calls,
                    )
                    print(f"{dtype} {n} {batch} C inv 0 {baseline:.2f} {native:.2f} "
                          f"{baseline / native:.3f}x {error:.2e}", flush=True)
                torch.cuda.empty_cache()


def main():
    parser = ArgumentParser(description=__doc__)
    sweep = parser.add_mutually_exclusive_group()
    sweep.add_argument("--small", action="store_true", help="Sweep small batch systems")
    sweep.add_argument("--multi-rhs", action="store_true", help="Sweep dense matrix right-hand sides")
    sweep.add_argument("--inverse", action="store_true", help="Sweep EXL3-style strided lower blocks")
    sweep.add_argument("--batch-sweep", action="store_true", help="Sweep measured high-batch bands")
    parser.add_argument("--repeats", type=int, default=25)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    orders = tuple(range(4, 17)) if args.small else (33, 36, 40, 44, 48, 52, 56, 60, 64)
    batches = (1, 7, 31, 64, 128, 256, 257, 511, 512) if args.small else range(64, 513, 64)
    torch.manual_seed(27)
    print(torch.cuda.get_device_name(), torch.__version__)
    print("dtype order batch layout op columns torch_us dispatch_us speedup residual", flush=True)
    if args.inverse:
        sweep_inverse(args.repeats)
        return
    if args.batch_sweep:
        sweep_batches(args.repeats)
        return
    columns = (2, 4, 8, 12, 16, 24, 32, 48, 64) if args.multi_rhs else (1,)
    if args.multi_rhs:
        orders = (2, 6, 8, 9, 12, 15, 16, 17, 20, 24, 28, 31, 32)
        batches = (1, 3, 16, 64, 128, 257, 512)
    for dtype in (torch.float32, torch.float64):
        for n in orders:
            for batch in batches:
                matrix = torch.randn((batch, n, n), device="cuda", dtype=dtype) * .035
                matrix.diagonal(dim1=-2, dim2=-1).add_(1.5)
                matrix = matrix.roll(1, dims=-2)
                for width in columns:
                    rhs = torch.randn((batch, n, width), device="cuda", dtype=dtype)
                    if not solve_ex_supported(matrix, rhs):
                        continue
                    reference = torch.linalg.solve(matrix.double(), rhs.double())
                    for layout, operand in (("C", matrix), ("F", matrix.mT.contiguous().mT)):
                        result = linalg_dispatch("solve_ex", operand, rhs)
                        error = ((result.result.double() - reference).norm() / reference.norm()).item()
                        assert error < 1e-6 and not result.info.any()
                        for name in ("solve", "solve_ex"):
                            torch_op = getattr(torch.linalg, name)
                            baseline, native = measure(
                                (lambda: torch_op(operand, rhs), lambda: linalg_dispatch(name, operand, rhs)), args.repeats,
                            )
                            print(f"{dtype} {n} {batch} {layout} {name} {width} {baseline:.2f} {native:.2f} "
                                  f"{baseline / native:.3f}x {error:.2e}", flush=True)


if __name__ == "__main__":
    main()
