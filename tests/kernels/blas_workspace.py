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
    """Exclude cuBLAS and hipBLASLt workspace from a measured call.

    PyTorch obtains GEMM workspaces from the caching allocator, so
    ``max_memory_allocated`` includes them even after the same shape was
    warmed up. Disable both workspaces for the measured call and restore the
    caller's values afterwards, including when the measured call fails.
    """

    saved = _workspace_sizes()
    try:
        _set_workspace_sizes(0, 0)
        yield
    finally:
        _set_workspace_sizes(*saved)
