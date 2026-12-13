# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Measure warm CUDA/HIP FP64 solve latency on CPTC YAQA operand views."""

import argparse
from statistics import median
from time import perf_counter

import torch

from gptqmodel_torch.linalg._gpu_solve_triangular import solve_triangular, try_cptc_feedback
from gptqmodel_torch.unit_lower_solve_cuda import triangular_solve


WIDTHS = (512, 528, 640, 768, 896, 1024, 1152, 1536, 2048, 2304, 2560, 3072, 3584, 3840, 4096)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interleaved", action="store_true", help="use row-major Cholesky storage")
    parser.add_argument("--yaqa-output", action="store_true", help="measure the full YAQA solve, diagonal clearing and FP32 output")
    parser.add_argument("--repetitions", type=int, default=40)
    args = parser.parse_args()
    if args.repetitions <= 0:
        parser.error("--repetitions must be positive")

    print(torch.cuda.get_device_name(), torch.__version__)
    labels = ["Torch", "General native", "Strided native"]
    if args.yaqa_output:
        labels.append("Fused")
    print("width rows | " + " | ".join(f"{label} event/wall µs" for label in labels)
          + " | Torch / selected | Strided native / selected")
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

        calls = [lambda op=op: run(op) for op in (torch.linalg.solve_triangular, triangular_solve, solve_triangular)]
        reference = calls[0]()
        for call in calls[1:]:
            torch.testing.assert_close(call(), reference, rtol=1e-6 if args.yaqa_output else 1e-13,
                                       atol=1e-7 if args.yaqa_output else 1e-14)
        if args.yaqa_output:
            def fused():
                return try_cptc_feedback(factor, rows)

            torch.testing.assert_close(fused(), calls[-1](), rtol=0, atol=0)
            calls.append(fused)

        timings = _measure(calls, args.repetitions)
        columns = " | ".join(f"{event:8.2f} / {wall:8.2f}" for event, wall in timings)
        print(
            f"{width:5d} {rows:4d} | {columns} | {timings[0][1] / timings[-1][1]:.2f}x"
            f" | {timings[2][1] / timings[-1][1]:.2f}x",
            flush=True,
        )



if __name__ == "__main__":
    main()
