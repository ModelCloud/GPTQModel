# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Workspace restoration for peak-memory measurements."""

import pytest
import torch

from tests.kernels.blas_workspace import isolated_blas_workspace


_HAS_WORKSPACE_CONTROLS = torch.backends.cuda.is_built() and all(
    hasattr(torch.backends.cuda, name)
    for name in ("cublas_workspace_size", "cublaslt_workspace_size")
)
pytestmark = pytest.mark.skipif(
    not _HAS_WORKSPACE_CONTROLS, reason="requires BLAS workspace controls"
)


def _workspace_sizes() -> tuple[int, int]:
    return (
        torch.backends.cuda.cublas_workspace_size(),
        torch.backends.cuda.cublaslt_workspace_size(),
    )


def _set_workspace_sizes(cublas_bytes: int, cublaslt_bytes: int) -> None:
    torch.backends.cuda.cublas_workspace_size(cublas_bytes)
    torch.backends.cuda.cublaslt_workspace_size(cublaslt_bytes)


def _nonzero_sizes() -> tuple[int, int]:
    original = _workspace_sizes()
    return (
        max(1, original[0] // 2 + 1),
        max(1, original[1] // 2 + 1),
    )


@pytest.mark.parametrize("raise_inside", [False, True])
def test_isolated_blas_workspace_zeroes_and_restores_sizes(raise_inside):
    original = _workspace_sizes()
    saved = _nonzero_sizes()
    try:
        _set_workspace_sizes(*saved)
        if raise_inside:
            with pytest.raises(RuntimeError, match="measured call failed"):
                with isolated_blas_workspace():
                    assert _workspace_sizes() == (0, 0)
                    raise RuntimeError("measured call failed")
        else:
            with isolated_blas_workspace():
                assert _workspace_sizes() == (0, 0)
        assert _workspace_sizes() == saved
    finally:
        _set_workspace_sizes(*original)
