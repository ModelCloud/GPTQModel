# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pivoted-LU inverse of 64x64 FP32 matrices on Metal, with ``info``.

``inv_ex`` mirrors ``torch.linalg.inv_ex``: it returns ``(inverse, info)``
where ``info`` is zero for a successful factorization and the 1-based index of
the first exactly-zero pivot otherwise.  The factorization is right-looking LU
with partial pivoting (the algorithm LAPACK's ``getrf`` implements), followed
by one forward and one back substitution per identity column.

This module shares the optimized LU core with :mod:`gptqmodel_torch.linalg.inv`:
the only difference is the ``info`` epilogue, which the core writes directly to
a device tensor.  Nothing on the host reads it, so the default path never adds
a synchronisation for the status code; only ``check_errors=True`` touches it.

The kernel is written from the algorithm description, not ported from a
library.  References for the math and the GPU formulation:

* LAPACK ``dgetrf`` (partial-pivoted LU):
  https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dgetrf.f
* NVIDIA ``cuSOLVER`` ``getrf`` samples (pivoted LU on a GPU):
  https://github.com/NVIDIA/CUDALibrarySamples/tree/master/cuSOLVER/getrf

One threadgroup owns one matrix.  At ``n = 64`` the whole factor fits in
threadgroup memory (16 KiB), so the factorization, the row interchanges and
the substitutions all run against on-chip storage.  Warp 0 owns the pivot
search and the interchange, which leaves two threadgroup barriers per pivot
step, and the substitutions are eight-lane cooperative so each lane keeps only
8 values in registers.  The factors live in threadgroup memory, so the
caller's tensor is never written.
"""

from __future__ import annotations

from importlib import import_module

import torch

from ._bridge import metal_enabled, same_float_dtype


# ``gptqmodel_torch.linalg.__init__`` re-exports the ``inv`` *function*, which
# shadows the module attribute, so import the module explicitly by name.
_inv = import_module(".inv", __package__)


#: The validated envelope: exactly 64x64, FP32, MPS, any leading batch.
DIM = _inv.INV_DIM
THREADS = _inv.NT

#: The shared kernel body (the test asserts it is source-only and uses
#: warp shuffles).
_SOURCE = _inv._source(True)


def _kernel():
    return _inv._kernel(True)


def inv_ex_supported(A: torch.Tensor) -> bool:
    """Whether ``inv_ex(A)`` will take the Metal path.

    Cheap predicate: shape, dtype, device and the validated size only.  Every
    other size falls back to torch by returning ``False``.
    """

    if not isinstance(A, torch.Tensor) or not metal_enabled():
        return False
    if A.device.type != "mps" or A.dtype is not torch.float32:
        return False
    if A.dim() < 2 or A.shape[-1] != DIM or A.shape[-2] != DIM:
        return False
    return A.numel() > 0


def inv_ex(A: torch.Tensor, *, check_errors: bool = False):
    """Invert ``A`` on Metal, returning ``(inverse, info)`` like torch.

    ``A`` is ``(..., 64, 64)`` FP32 on MPS.  ``info`` is zero for every
    invertible matrix and the 1-based first zero pivot otherwise.  With
    ``check_errors=True`` a singular input raises ``torch.linalg.LinAlgError``;
    with the default ``False`` it never raises for a singular matrix.
    """

    if not inv_ex_supported(A):
        raise ValueError(
            "inv_ex expects a batched 64x64 FP32 MPS tensor, got "
            f"shape={tuple(A.shape)} dtype={A.dtype} device={A.device}"
        )
    if not same_float_dtype(A):
        raise ValueError("inv_ex expects a floating-point tensor")

    out, info = _inv._launch(A, need_info=True)
    inverse = _inv._to_torch(out, like=A).reshape(A.shape)
    info = torch.from_dlpack(info).to(device=A.device).reshape(A.shape[:-2])
    if check_errors and bool((info != 0).any()):
        raise torch.linalg.LinAlgError("inv_ex: matrix is singular")
    return inverse, info


__all__ = ["inv_ex", "inv_ex_supported"]
