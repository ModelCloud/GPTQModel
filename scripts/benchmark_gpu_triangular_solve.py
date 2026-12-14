# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure CUDA/HIP triangular solves on quantizer operand views."""

import argparse
from statistics import median
from time import perf_counter

import torch

from gptqmodel.utils.triangular import solve_triangular as quantizer_solve
from gptqmodel_torch.linalg._gpu_solve_triangular import (
    solve_triangular,
    solve_triangular_supported,
    try_cptc_feedback,
)
from gptqmodel_torch.unit_lower_solve_cuda import triangular_solve


WIDTHS = (
    256,
    272,
    512,
    528,
    640,
    768,
    896,
    1024,
    1152,
    1536,
    2048,
    2304,
    2560,
    3072,
    3584,
    3840,
    4096,
    6144,
    8192,
    12288,
)
SHAPES = tuple((width, rows) for rows in (8, 16) for width in WIDTHS)


def _operands(width, rows, interleaved):
    batch = width // rows
    torch.manual_seed(7)
    factor = torch.randn(width, width, device="cuda", dtype=torch.float64).tril() * 0.05
    factor.diagonal().fill_(1.5)
    if not interleaved:
        factor = factor.mT.contiguous().mT
    system = factor.reshape(batch, rows, batch, rows).diagonal(dim1=0, dim2=2).movedim(-1, 0).mT
    rhs = factor.reshape(width, batch, rows).permute(1, 2, 0)
    return factor, system, rhs


def _measure(calls, repetitions):
    for call in calls:
        for _ in range(12):
            call()
    torch.cuda.synchronize()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    device = [[] for _ in calls]
    wall = [[] for _ in calls]
    for sample in range(7):
        for position in range(len(calls)):
            index = (sample + position) % len(calls)
            call = calls[index]
            start = perf_counter()
            start_event.record()
            for _ in range(repetitions):
                call()
            end_event.record()
            end_event.synchronize()
            wall[index].append((perf_counter() - start) * 1e6 / repetitions)
            device[index].append(start_event.elapsed_time(end_event) * 1e3 / repetitions)
    return [(median(d), median(w)) for d, w in zip(device, wall)]


def _sweep_matrices(repetitions, *, padded=False):
    widths = (1, 7, 31, 64, 127, 192, 256, 257, 384, 512, 1024, 1536, 2048, 4096, 4608, 8192, 12288, 16384)
    print("dtype rows rhs_width layout upper unit torch_us previous_native_us dispatch_us torch_speedup")
    torch.manual_seed(197)
    for dtype in (torch.float32, torch.float64):
        for rows in range(2, 33):
            # Use a transposed slice of a larger factor, as in FitQ and Tetra.
            storage = torch.empty((rows * 2, rows * 3), device="cuda", dtype=dtype)
            system = storage[::2, ::3].mT
            system.normal_(std=0.05)
            system.diagonal().add_(1.2)
            for width in widths:
                upper = (rows + width) % 3 == 0
                unit = (rows + width) % 5 == 0
                for column_major in (False, True):
                    height, length = (width, rows) if column_major else (rows, width)
                    if padded:
                        storage = torch.randn((height + 2, length + 5), device="cuda", dtype=dtype)
                        rhs = storage[1:-1, 2 : length + 2]
                    else:
                        rhs = torch.randn((height, length), device="cuda", dtype=dtype)
                    if column_major:
                        rhs = rhs.mT
                    if not solve_triangular_supported(system, rhs, upper=upper, unitriangular=unit):
                        continue
                    calls = (
                        lambda: torch.linalg.solve_triangular(system, rhs, upper=upper, unitriangular=unit),
                        lambda: triangular_solve(system, rhs, upper=upper, unit_diagonal=unit),
                        lambda: quantizer_solve(system, rhs, upper=upper, unit_diagonal=unit),
                    )
                    reference = torch.linalg.solve_triangular(
                        system.double(), rhs.double(), upper=upper, unitriangular=unit
                    )
                    tolerance = 1e-6 if dtype == torch.float32 else 1e-13
                    torch.testing.assert_close(calls[-1]().double(), reference, rtol=tolerance, atol=tolerance)
                    ((_, torch_us), (_, previous_us), (_, dispatch_us)) = _measure(calls, repetitions)
                    print(
                        f"{str(dtype).removeprefix('torch.')} {rows} {width} {'padded-' if padded else ''}{'F' if column_major else 'C'} "
                        f"{int(upper)} {int(unit)} {torch_us:.2f} {previous_us:.2f} {dispatch_us:.2f} "
                        f"{torch_us / dispatch_us:.2f}x",
                        flush=True,
                    )


def _sweep_feedback(repetitions):
    torch.manual_seed(290)
    torch.set_float32_matmul_precision("highest")
    print("rows rhs_width trailing_width previous_us dispatch_us speedup")
    for rows in (16, 24):
        for width in (384, 768, 1536, 3072, 4608, 8192):
            for trailing_width in (128, 768, 2048, 4096):
                start = 16
                end = start + rows
                storage = torch.randn((end, end + trailing_width), device="cuda") * 0.035
                factor = storage[start:end, start:end].mT
                factor.diagonal().add_(1.5)
                trailing = storage[start:end, end:]
                error = torch.randn((width, rows), device="cuda").mT

                def previous():
                    return triangular_solve(factor, error).mT @ trailing

                def dispatch():
                    return quantizer_solve(factor, error).mT @ trailing

                torch.testing.assert_close(dispatch(), previous(), rtol=0, atol=0)
                (_, previous_us), (_, dispatch_us) = _measure((previous, dispatch), repetitions)
                print(
                    f"{rows} {width} {trailing_width} {previous_us:.2f} {dispatch_us:.2f} "
                    f"{previous_us / dispatch_us:.2f}x",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interleaved", action="store_true", help="use row-major Cholesky storage")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--yaqa-output", action="store_true", help="measure the full YAQA solve, diagonal clearing and FP32 output"
    )
    group.add_argument("--matrix-sweep", action="store_true", help="sweep small single systems with dense RHS layouts")
    group.add_argument("--feedback-sweep", action="store_true", help="sweep the quantizer solve and feedback multiply")
    group.add_argument(
        "--padded-rhs-sweep", action="store_true", help="sweep padded row-major and column-major RHS views"
    )
    parser.add_argument("--repetitions", type=int, default=40)
    args = parser.parse_args()
    if args.repetitions <= 0:
        parser.error("--repetitions must be positive")

    print(torch.cuda.get_device_name(), torch.__version__)
    if args.matrix_sweep or args.padded_rhs_sweep:
        _sweep_matrices(args.repetitions, padded=args.padded_rhs_sweep)
        return
    if args.feedback_sweep:
        _sweep_feedback(args.repetitions)
        return
    print(
        "width rows | "
        + " | ".join(
            f"{label} event/wall µs"
            for label in (
                ("Torch", "General native", "Strided native", "Fused")
                if args.yaqa_output
                else ("Torch", "General native", "Strided native")
            )
        )
        + " | Torch / selected | Strided native / selected"
    )
    for width, rows in SHAPES:
        factor, system, rhs = _operands(width, rows, args.interleaved)
        groups = width // rows
        diagonal = torch.arange(groups, device=factor.device) if args.yaqa_output else None

        def run(op):
            result = op(system, rhs, upper=True)
            if diagonal is None:
                return result
            result = result.permute(2, 0, 1).contiguous().view(width, width)
            result.view(groups, rows, groups, rows)[diagonal, :, diagonal, :] = 0
            return result.float()

        operations = [torch.linalg.solve_triangular]
        if solve_triangular_supported(system, rhs, upper=True):
            operations.extend((triangular_solve, solve_triangular))
        calls = [lambda op=op: run(op) for op in operations]
        reference = calls[0]()
        for call in calls[1:]:
            torch.testing.assert_close(
                call(), reference, rtol=1e-6 if args.yaqa_output else 1e-13, atol=1e-7 if args.yaqa_output else 1e-14
            )
        if args.yaqa_output:

            def fused():
                return try_cptc_feedback(factor, rows)

            if len(calls) == 3:
                torch.testing.assert_close(fused(), calls[-1](), rtol=0, atol=0)
            else:
                torch.testing.assert_close(fused(), reference.float(), rtol=1e-6, atol=1e-12)
            calls.append(fused)

        timings = _measure(calls, args.repetitions)
        columns = " | ".join(f"{event:8.2f} / {wall:8.2f}" for event, wall in timings)
        strided = timings[2][1] / timings[-1][1] if len(timings) > 3 else float("nan")
        print(
            f"{width:5d} {rows:4d} | {columns} | {timings[0][1] / timings[-1][1]:.2f}x | {strided:.2f}x",
            flush=True,
        )


if __name__ == "__main__":
    main()
