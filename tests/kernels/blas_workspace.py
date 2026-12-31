# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""BLAS workspace isolation for peak-memory measurements."""

from contextlib import contextmanager

import torch


def _workspace_sizes() -> tuple[int, int]:
    return (
        torch.backends.cuda.cublas_workspace_size(),
        torch.backends.cuda.cublaslt_workspace_size(),
    )


def _set_workspace_sizes(cublas_bytes: int, cublaslt_bytes: int) -> None:
    torch.backends.cuda.cublas_workspace_size(cublas_bytes)
    torch.backends.cuda.cublaslt_workspace_size(cublaslt_bytes)


@contextmanager
def isolated_blas_workspace():
    """Exclude BLAS workspace from a measured call.

    PyTorch can allocate GEMM workspace after warmup, and
    ``max_memory_allocated`` counts those bytes. Set both BLAS and BLASLt
    workspace limits to zero for the scope and restore the caller's values
    on exit.
    """

    saved = _workspace_sizes()
    try:
        _set_workspace_sizes(0, 0)
        yield
    finally:
        _set_workspace_sizes(*saved)


def cuda_peak_bytes(fn, *, warmup: int = 1) -> tuple[int, torch.Tensor]:
    """Measure peak live bytes above the warmed baseline on the current device."""

    with isolated_blas_workspace(), torch.inference_mode():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        output = fn()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - baseline
    return peak, output
