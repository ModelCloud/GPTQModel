# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Measure the Metal Hessian inverse-Cholesky factor against the torch MPS chain.

Accuracy is reported first, against a float64 reference: an FP32 speed win is
only meaningful if the factor stays at least as accurate as the sequence it
replaces. Speed is the median of warm runs of the full
``recover_damped_hessian_factor`` (probe plus inverse).

The float64 reference is computed through ``cholesky_upper`` because macOS
Accelerate corrupts the heap on its raw ``uplo='U'`` path for float64
(see docs/macos-accelerate-upper-cholesky.md).

    .venv/bin/python -m tests.benchmark_mlx_linalg_mps --verify
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np
import torch

from gptqmodel.utils.kernel import KernelConfig, configure_kernel
from gptqmodel.utils.torch_linalg import cholesky_upper


def _relative(actual, expected) -> float:
    actual = np.asarray(actual.detach().cpu() if torch.is_tensor(actual) else actual, np.float64)
    expected = np.asarray(expected.detach().cpu() if torch.is_tensor(expected) else expected, np.float64)
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def _reference_factor(H: torch.Tensor) -> torch.Tensor:
    factor = torch.linalg.cholesky(H)
    return cholesky_upper(torch.cholesky_inverse(factor))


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
    parser.add_argument(
        "--host",
        action="store_true",
        help="keep the Hessian on the CPU and let the Metal path stage it",
    )
    args = parser.parse_args()

    if not torch.backends.mps.is_available():
        raise SystemExit("MPS is required")

    from gptqmodel.quantization.gptq import recover_damped_hessian_factor

    device = "cpu" if args.host else "mps"
    baseline = "Torch CPU" if args.host else "Torch MPS"

    accuracy_rows = []
    speed_rows = []
    for n in args.sizes:
        torch.manual_seed(0)
        a = torch.randn(n, n, dtype=torch.float64)
        base = a @ a.T + n * torch.eye(n, dtype=torch.float64)
        # The recovery damps the diagonal itself; build the reference from the
        # same damped matrix so the error is not just the damping.
        damped = base.clone()
        damped.diagonal().add_(0.01 * damped.diagonal().mean())
        reference = _reference_factor(damped)
        H = base.float().to(device)

        configure_kernel(KernelConfig(metal_linalg=False))
        torch_factor = recover_damped_hessian_factor(H, damp_percent=0.01, damp_auto_increment=0.0, name="bench")[0]
        torch_ms = _median_ms(
            lambda: recover_damped_hessian_factor(H, damp_percent=0.01, damp_auto_increment=0.0, name="bench"),
            args.iterations,
        )

        configure_kernel(KernelConfig(metal_linalg=True))
        metal_factor = recover_damped_hessian_factor(H, damp_percent=0.01, damp_auto_increment=0.0, name="bench")[0]
        metal_ms = _median_ms(
            lambda: recover_damped_hessian_factor(H, damp_percent=0.01, damp_auto_increment=0.0, name="bench"),
            args.iterations,
        )

        torch_error = _relative(torch_factor, reference)
        metal_error = _relative(metal_factor, reference)
        accuracy_rows.append((n, torch_error, metal_error, _relative(metal_factor, torch_factor)))
        if args.verify and metal_error > torch_error * 1.25:
            raise SystemExit(f"accuracy regressed at n={n}: {metal_error:.2e} vs {torch_error:.2e}")
        speed_rows.append((n, torch_ms, metal_ms, torch_ms / metal_ms))

    print(f"| Hessian | {baseline} vs FP64 | Metal vs FP64 | Metal vs {baseline} |")
    print("| --- | ---: | ---: | ---: |")
    for n, torch_error, metal_error, cross in accuracy_rows:
        print(f"| {n}x{n} | {torch_error:.1e} | {metal_error:.1e} | {cross:.1e} |")

    print()
    print(f"| Hessian | {baseline} | Metal | Speedup |")
    print("| --- | ---: | ---: | ---: |")
    for n, torch_ms, metal_ms, speedup in speed_rows:
        print(f"| {n}x{n} | {torch_ms:.2f} ms | {metal_ms:.2f} ms | {speedup:.2f}x |")


if __name__ == "__main__":
    main()
