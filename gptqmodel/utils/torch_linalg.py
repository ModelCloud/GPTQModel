# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Backend-safe torch linear algebra helpers.

macOS ships Accelerate as PyTorch's CPU LAPACK.  Its ``dpotrf``/``spotrf``
``uplo='U'`` path corrupts the heap for **float64** matrices with roughly 1450
or more rows, and the process then dies later in GC or ``free`` -- not at the
call.  ``torch.linalg.cholesky(A, upper=True)`` and
``torch.linalg.cholesky_ex(A, upper=True)`` both take that path; the lower
factor and ``torch.cholesky_inverse`` are unaffected.

For a symmetric positive-definite matrix the upper factor is exactly the
transpose of the lower factor, and the lower path is clean, so on macOS we
compute the lower factor and transpose it.  The values are bit-identical
(checked at 64...1440 rows for float64, including batched input).  Below
``MIN_TRANSPOSED_UPPER_DIM`` the raw ``upper=True`` call is kept verbatim, so
small matrices and their consumers are bit-for-bit unchanged.  The
transpose is metadata-only, so an ``out`` tensor keeps its single full-size
buffer; only the strides differ (C-contiguous instead of F-contiguous), which
no consumer observes.

Every caller here passes a symmetric positive-definite matrix: an inverse
Hessian or a Cholesky factor of one.  Do not use this helper for a
non-symmetric matrix, where ``upper=True`` and the transpose of the lower
factor differ (they read opposite triangles).
"""

from __future__ import annotations

import sys

import torch

from gptqmodel_torch.linalg._gpu_dispatch import linalg_dispatch


#: Whether this host carries the Accelerate ``uplo='U'`` heap-corruption bug.
_ACCELERATE_UPPER_CHOLESKY_BUG = sys.platform == "darwin"

#: Smallest side length where the Accelerate upper path corrupts the heap.
#: 1024 rows is verified clean and 1536 crashes; the crossover is ~1450, so the
#: switch happens well below it.  Smaller matrices keep the exact previous call.
MIN_TRANSPOSED_UPPER_DIM = 1024


def uses_transposed_upper(matrix: torch.Tensor) -> bool:
    """Whether :func:`cholesky_upper` will avoid the Accelerate upper path."""

    return (
        _ACCELERATE_UPPER_CHOLESKY_BUG
        and matrix.device.type == "cpu"
        and matrix.dtype is torch.float64
        and matrix.shape[-1] >= MIN_TRANSPOSED_UPPER_DIM
    )


def cholesky_upper(matrix: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    """Return the upper Cholesky factor of a symmetric positive-definite matrix.

    Equivalent to ``torch.linalg.cholesky(matrix, upper=True)``, but avoids the
    Accelerate ``uplo='U'`` heap corruption on macOS float64.  ``out`` keeps the
    in-place contract where the caller relies on it.
    """

    if uses_transposed_upper(matrix):
        # Factor the lower triangle, then flip the *strides* (not the data).
        # ``transpose_`` is metadata-only, so the in-place ``out`` contract
        # keeps its single full-size buffer.
        if out is None:
            return torch.linalg.cholesky(matrix).transpose_(-2, -1)
        torch.linalg.cholesky(matrix, out=out)
        return out.transpose_(-2, -1)

    if out is None:
        return linalg_dispatch("cholesky", matrix, upper=True)
    return torch.linalg.cholesky(matrix, upper=True, out=out)


__all__ = ["MIN_TRANSPOSED_UPPER_DIM", "cholesky_upper", "uses_transposed_upper"]
