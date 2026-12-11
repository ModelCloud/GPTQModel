# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Cholesky factorization of a dense FP32 SPD matrix.

Measured outcome (Apple M-series, MLX 0.32, torch 2.17 nightly)
---------------------------------------------------------------
The previous implementation was a blocked Metal kernel: one launch per
diagonal block, one per panel, plus ``gemm.fp32_gemm`` per trailing update.
At n=2048 that is hundreds of dispatches, and it measured 0.08-0.36x of
``torch.linalg.cholesky`` on MPS.

Two facts decide the implementation:

* MLX's GPU stream costs about 0.2 ms per ``mx.eval`` + ``mx.synchronize``
  on this host.  Even a trivial 64x64 elementwise kernel needs ~0.2 ms of
  stream overhead, which is already most of torch's entire MPS dispatch for
  these shapes.  A fused threadgroup kernel therefore cannot win, and the
  blocked kernel loses by more.
* MLX's CPU stream (Accelerate/LAPACK) does the same factorization in
  ~0.06 ms at n=64 and ~0.70 ms at n=1024, i.e. 1.75-4.8x faster than
  torch's MPS path, with no GPU synchronisation on the critical path.

So the winning envelope delegates to ``mx.linalg.cholesky`` on the CPU
stream, which is still MLX JIT (no binary is built or shipped) and keeps the
same torch-shaped contract.  Above the measured crossover the CPU stream
loses to torch MPS (n=1536: 1.08x, n=1792: 0.95x, n=2048: 0.67x), so those
sizes are left to the torch fallback.

The factorization reads the lower triangle only, like LAPACK ``potrf``; the
caller is expected to pass an SPD matrix.  Only square FP32 matrices on an
MPS device with ``64 <= n <= 1024`` and ``n % 32 == 0`` are handled here;
everything else makes :func:`cholesky_supported` return ``False``.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from ._bridge import (
    aligned,
    matrix_ok,
    metal_enabled,
    mx,
    same_float_dtype,
    to_mx,
)


#: Smallest supported matrix.
MIN_DIM = 64

#: Largest measured winner.  The CPU stream still beats torch MPS at 1280
#: (1.48x) and 1536 (1.08x), but those margins are close enough to machine
#: variance that the envelope stops at 1024 (1.76x) to keep the gate honest.
MAX_DIM = 1024

#: Supported dimensions are a multiple of this.
DIM_STEP = 32


def cholesky_supported(matrix: torch.Tensor, *, upper: bool = False) -> bool:
    """Whether :func:`cholesky` handles ``matrix`` on the MLX path."""

    if not metal_enabled() or not torch.is_tensor(matrix):
        return False
    if matrix.device.type != "mps" or not same_float_dtype(matrix):
        return False
    if matrix.dtype is not torch.float32:
        return False
    if not matrix_ok(matrix, dims=2, square=True):
        return False
    n = int(matrix.shape[-1])
    return MIN_DIM <= n <= MAX_DIM and aligned(n, DIM_STEP)


def _factorize(matrix: torch.Tensor, *, upper: bool, need_info: bool = True):
    """Return ``(factor, info)`` with ``factor`` in ``matrix``'s layout.

    ``info`` is only meaningful for :func:`cholesky_ex`.  The plain
    :func:`cholesky` entry point only needs a yes/no validity gate, so
    ``need_info=False`` avoids the O(n) Python scan and, more importantly, the
    ``.tolist()`` host round-trip that forced a synchronisation on the
    critical path.
    """

    a = to_mx(matrix)
    # The CPU stream avoids MLX's ~0.2 ms GPU evaluation/synchronisation
    # floor; LAPACK on the CPU is also simply faster at these sizes.  Pass the
    # CPU stream explicitly instead of opening a stream context: the
    # factorization runs on the CPU and the eval is synchronous, so the
    # context manager only adds Python overhead on this hot path.
    factor_mx = mx.linalg.cholesky(a, stream=mx.cpu)

    # The factor already lives on the CPU (LAPACK stream).  ``__array__`` is a
    # zero-copy view that also materialises the lazy array, so the tiny
    # diagonal reduction below costs microseconds instead of an extra MLX
    # dispatch plus a scalar ``.item()`` sync.
    diag = np.diagonal(np.asarray(factor_mx))
    info = 0
    if need_info:
        # LAPACK reports the 1-based order of the first leading minor that is
        # not positive definite, i.e. the first non-positive (or non-finite)
        # diagonal entry of the factor.
        bad = ~np.isfinite(diag) | (diag <= 0.0)
        if bool(bad.any()):
            info = int(np.argmax(bad)) + 1
    else:
        # ``cholesky`` only needs to know whether to raise, not *where*.  The
        # detailed index is recomputed only on the rare failure path.  A
        # finite min and max is equivalent to "every entry finite and > 0"
        # (min catches NaN/negatives, max catches +inf) without allocating a
        # full boolean mask.
        smallest = float(diag.min())
        largest = float(diag.max())
        if (
            not math.isfinite(smallest)
            or smallest <= 0.0
            or not math.isfinite(largest)
        ):
            bad = ~np.isfinite(diag) | (diag <= 0.0)
            info = int(np.argmax(bad)) + 1

    # The numpy view above already materialised ``factor_mx``, so a second
    # ``mx.eval`` + ``mx.synchronize`` (what ``to_torch`` does) is redundant
    # here and would add a stream round-trip.  DLPack then hands the buffer to
    # torch, which moves it to the caller's MPS device in one copy.
    factor = torch.from_dlpack(factor_mx).to(device=matrix.device, dtype=matrix.dtype)
    if upper:
        factor = factor.transpose(-1, -2)
    return factor, info


def cholesky(matrix: torch.Tensor, *, upper: bool = False) -> torch.Tensor:
    """Return the Cholesky factor of ``matrix`` (lower unless ``upper``)."""

    if not cholesky_supported(matrix, upper=upper):
        raise ValueError(
            "MLX cholesky needs a square FP32 MPS matrix with a dimension that "
            f"is between {MIN_DIM} and {MAX_DIM} and a multiple of {DIM_STEP}"
        )
    factor, info = _factorize(matrix, upper=upper, need_info=False)
    if info:
        raise torch.linalg.LinAlgError(
            "torch.linalg.cholesky: The factorization could not be completed because "
            f"the input is not positive-definite (the leading minor of order {info} "
            "is not positive-definite)."
        )
    return factor


def cholesky_ex(
    matrix: torch.Tensor, *, upper: bool = False, check_errors: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(factor, info)`` like :func:`torch.linalg.cholesky_ex`."""

    if not cholesky_supported(matrix, upper=upper):
        raise ValueError(
            "MLX cholesky_ex needs a square FP32 MPS matrix with a dimension that "
            f"is between {MIN_DIM} and {MAX_DIM} and a multiple of {DIM_STEP}"
        )
    factor, info = _factorize(matrix, upper=upper)
    info_tensor = torch.tensor(info, dtype=torch.int32, device=matrix.device)
    if info and check_errors:
        raise torch.linalg.LinAlgError(
            "torch.linalg.cholesky_ex: The factorization could not be completed because "
            f"the input is not positive-definite (the leading minor of order {info} "
            "is not positive-definite)."
        )
    return factor, info_tensor


__all__ = ["cholesky", "cholesky_ex", "cholesky_supported"]
