# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure warm CUDA/HIP FP64 solve latency on CPTC YAQA operand views."""

import argparse
from statistics import median
from time import perf_counter

import torch

from gptqmodel_torch.linalg._gpu_solve_triangular import solve_triangular
from gptqmodel_torch.unit_lower_solve_cuda import triangular_solve


SHAPES = (
    (512, 8), (640, 8), (768, 8), (1024, 8), (1536, 8), (2048, 8), (3072, 8), (4096, 8),
    (512, 16), (640, 16), (768, 16), (1024, 16), (1536, 16), (2048, 16), (3072, 16), (4096, 16),
)


def _operands(width, rows, interleaved):
    batch = width // rows
    torch.manual_seed(7)
    factor = torch.randn(width, width, device="cuda", dtype=torch.float64).tril() * 0.05
    factor.diagonal().fill_(1.5)
    if not interleaved:
        factor = factor.mT.contiguous().mT
    system = factor.reshape(batch, rows, batch, rows).diagonal(dim1=0, dim2=2).movedim(-1, 0).mT
    rhs = factor.reshape(width, batch, rows).permute(1, 2, 0)
    return system, rhs


def _measure(fn, repetitions):
    for _ in range(12):
        fn()
    torch.cuda.synchronize()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    device, wall = [], []
    for _ in range(5):
        start = perf_counter()
        start_event.record()
        for _ in range(repetitions):
            fn()
        end_event.record()
        end_event.synchronize()
        wall.append((perf_counter() - start) * 1e6 / repetitions)
        device.append(start_event.elapsed_time(end_event) * 1e3 / repetitions)
    return median(device), median(wall)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interleaved", action="store_true", help="use row-major Cholesky storage")
    parser.add_argument("--yaqa-output", action="store_true", help="include YAQA's output permutation and copy")
    parser.add_argument("--repetitions", type=int, default=40)
    args = parser.parse_args()
    if args.repetitions <= 0:
        parser.error("--repetitions must be positive")

    print(torch.cuda.get_device_name(), torch.__version__)
    print("width rows | Torch event/wall µs | Existing event/wall µs | Custom event/wall µs | Torch / Custom")
    for width, rows in SHAPES:
        factor, rhs = _operands(width, rows, args.interleaved)

        def run(op):
            result = op(factor, rhs, upper=True)
            return result.permute(2, 0, 1).contiguous() if args.yaqa_output else result

        reference = run(torch.linalg.solve_triangular)
        for op in (triangular_solve, solve_triangular):
            torch.testing.assert_close(run(op), reference, rtol=1e-13, atol=1e-14)

        timings = [
            _measure(lambda: run(op), args.repetitions)
            for op in (torch.linalg.solve_triangular, triangular_solve, solve_triangular)
        ]
        columns = " | ".join(f"{event:8.2f} / {wall:8.2f}" for event, wall in timings)
        print(f"{width:5d} {rows:4d} | {columns} | {timings[0][1] / timings[-1][1]:.2f}x", flush=True)


if __name__ == "__main__":
    main()
