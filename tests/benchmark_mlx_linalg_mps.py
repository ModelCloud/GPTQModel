# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Measure the Metal Hessian inverse-Cholesky factor against the torch MPS chain.

Accuracy is reported first, against a float64 reference: an FP32 speed win is
only meaningful if the factor stays at least as accurate as the sequence it
replaces. Speed is the median of warm runs of the full
``recover_damped_hessian_factor`` (probe plus inverse).

The float64 reference is capped at 1024 rows because torch's float64 CPU
Cholesky intermittently segfaults at 2048+ on this macOS/PyTorch pair. Larger
sizes compare the two FP32 paths against each other instead.

    .venv/bin/python -m tests.benchmark_mlx_linalg_mps --verify
"""

from __future__ import annotations

import argparse
import os
import statistics
import time

import numpy as np
import torch


#: Above this size the FP64 CPU reference is skipped (torch segfaults here).
FP64_REFERENCE_MAX = 1024


def _relative(actual, expected) -> float:
    actual = np.asarray(actual.detach().cpu() if torch.is_tensor(actual) else actual, np.float64)
    expected = np.asarray(expected.detach().cpu() if torch.is_tensor(expected) else expected, np.float64)
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def _reference_factor(H: torch.Tensor) -> torch.Tensor:
    factor = torch.linalg.cholesky(H)
    return torch.linalg.cholesky(torch.cholesky_inverse(factor), upper=True)


def _median_ms(fn, iterations: int) -> float:
    for _ in range(3):
        fn()
    torch.mps.synchronize()
    samples = []
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        torch.mps.synchronize()
        samples.append((time.perf_counter() - start) * 1e3)
    return statistics.median(samples)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[1024, 2048, 4096])
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--verify", action="store_true", help="abort when accuracy regresses")
    args = parser.parse_args()

    if not torch.backends.mps.is_available():
        raise SystemExit("MPS is required")

    from gptqmodel.quantization.gptq import recover_damped_hessian_factor

    accuracy_rows = []
    speed_rows = []
    for n in args.sizes:
        torch.manual_seed(0)
        a = torch.randn(n, n, dtype=torch.float64)
        base = a @ a.T + n * torch.eye(n, dtype=torch.float64)
        reference = None
        if n <= FP64_REFERENCE_MAX:
            # The recovery damps the diagonal itself; build the reference from
            # the same damped matrix so the error is not just the damping.
            damped = base.clone()
            damped.diagonal().add_(0.01 * damped.diagonal().mean())
            reference = _reference_factor(damped)
        H = base.float().to("mps")

        os.environ["GPTQMODEL_DISABLE_MLX_LINALG"] = "1"
        torch_factor = recover_damped_hessian_factor(H, damp_percent=0.01, damp_auto_increment=0.0, name="bench")[0]
        torch_ms = _median_ms(
            lambda: recover_damped_hessian_factor(H, damp_percent=0.01, damp_auto_increment=0.0, name="bench"),
            args.iterations,
        )

        os.environ["GPTQMODEL_DISABLE_MLX_LINALG"] = "0"
        metal_factor = recover_damped_hessian_factor(H, damp_percent=0.01, damp_auto_increment=0.0, name="bench")[0]
        metal_ms = _median_ms(
            lambda: recover_damped_hessian_factor(H, damp_percent=0.01, damp_auto_increment=0.0, name="bench"),
            args.iterations,
        )

        if reference is None:
            accuracy_rows.append((n, None, None, _relative(metal_factor, torch_factor)))
        else:
            torch_error = _relative(torch_factor, reference)
            metal_error = _relative(metal_factor, reference)
            accuracy_rows.append((n, torch_error, metal_error, _relative(metal_factor, torch_factor)))
            if args.verify and metal_error > torch_error * 1.25:
                raise SystemExit(f"accuracy regressed at n={n}: {metal_error:.2e} vs {torch_error:.2e}")
        speed_rows.append((n, torch_ms, metal_ms, torch_ms / metal_ms))

    print("| Hessian | Torch MPS vs FP64 | Metal vs FP64 | Metal vs Torch MPS |")
    print("| --- | ---: | ---: | ---: |")
    for n, torch_error, metal_error, cross in accuracy_rows:
        left = "-" if torch_error is None else f"{torch_error:.1e}"
        right = "-" if metal_error is None else f"{metal_error:.1e}"
        print(f"| {n}x{n} | {left} | {right} | {cross:.1e} |")

    print()
    print("| Hessian | Torch MPS | Metal | Speedup |")
    print("| --- | ---: | ---: | ---: |")
    for n, torch_ms, metal_ms, speedup in speed_rows:
        print(f"| {n}x{n} | {torch_ms:.2f} ms | {metal_ms:.2f} ms | {speedup:.2f}x |")


if __name__ == "__main__":
    main()
