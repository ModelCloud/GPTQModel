# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Blocked triangular solve (TRSM) on Metal.

``solve_triangular`` mirrors
``torch.linalg.solve_triangular(A, B, upper=..., left=..., unitriangular=...)``
for a narrow, validated FP32 envelope.

The factor is split into 16-wide diagonal blocks and solved by the classic
blocked TRSM recurrence

    X_i = A_ii^-1 (B_i - sum_{j<i} A_ij X_j)      (lower)
    X_i = A_ii^-1 (B_i - sum_{j>i} A_ij X_j)      (upper)

where the diagonal solve is a forward/back substitution and the trailing
right-hand side update is a dense GEMM (the operation
:func:`gptqmodel_torch.linalg.gemm.fp32_gemm` implements).  A separate launch
per block would cost more in Metal command-buffer latency than the arithmetic,
so one fused kernel owns a (batch, 32-column) tile and walks the whole block
sequence internally.  The update is still the same blocked GEMM; fusing it
removes the per-launch latency that made the naive blocked form slower than
torch.

Algorithm references (the Metal below is written from this math, not copied):

* J. B. White et al., "Toward Portable GPU Performance: Julia Recursive
  Implementation of TRMM and TRSM", arXiv:2504.13821 (2025).
  https://arxiv.org/abs/2504.13821
* "Hierarchical Shared Memory-Aware Optimization for TRSM on GPU Platforms",
  arXiv:2608.25469 (2026).  https://arxiv.org/abs/2608.25469
* E. Elmroth and F. Gustavson, "Applying Recursion to Serial and Parallel QR
  Factorization", SIAM J. Sci. Comput. 22(4), 2000 -- the recursive blocked
  formulation GPU libraries such as cuSOLVER and rocSOLVER use for TRSM.

The validated envelope is FP32, MPS, contiguous, ``256 <= n <= 512`` with
``n`` a multiple of 64, matching batch dimensions, and ``batch * rhs_columns
>= 1024``.  That is the region measured to beat native
``torch.linalg.solve_triangular`` on MPS (see
``tests/test_metal_solve_triangular.py``); narrower or wider shapes fall back
to torch because they lose on launch overhead or per-threadgroup serial work.
``left=False`` is reduced to the left solve through the transpose identity
``X A = B  <=>  A^T X^T = B^T``.
"""

from __future__ import annotations

import torch

from ._bridge import metal_enabled, same_device, same_float_dtype, to_mx, to_torch


__all__ = ["solve_triangular", "solve_triangular_supported"]


#: Width of the diagonal blocks.  The serial substitution work grows with the
#: block width, so a narrow block keeps the 32 active RHS lanes from becoming
#: the critical path; 16 measured best, with 8 losing to the extra barriers.
BLOCK = 16

#: Alignment the public envelope still requires.  The kernel only needs the
#: smaller block alignment, but this keeps the measured winning window exactly
#: as it was validated.
ENVELOPE_BLOCK = 64

#: Columns each fused threadgroup owns.  One lane per column runs the
#: substitution, so this is also the number of active substitution threads.
FUSED_COLS = 32

#: Threads per fused threadgroup.  Only ``FUSED_COLS`` run the substitution;
#: all of them share the staging copies and the trailing GEMM update.
FUSED_THREADS = 256


_FUSED_SOLVE_SOURCE = r"""
    // One threadgroup owns one (batch, 32-column) tile and walks the whole
    // block sequence internally.  A separate kernel launch per diagonal block
    // costs ~0.1 ms of command-buffer latency on Metal, which dwarfs the
    // arithmetic for every size this op supports; fusing the diagonal
    // substitution and the trailing GEMM update into one launch removes it.
    threadgroup float As[B][B];
    threadgroup float Xs[B][KT];

    uint tid = thread_position_in_threadgroup.x;
    uint tile = thread_position_in_grid.x / T;
    uint col0 = tile * KT;
    uint batch = threadgroup_position_in_grid.y;

    const device float* Ab = A + ulong(batch) * N * N;
    const device float* Rb = R + ulong(batch) * N * K;
    device float* Yb = Y + ulong(batch) * N * K;

    const uint kc4 = KT / 4u;
    for (uint step = 0; step < NB; ++step) {
        uint bi = UPPER ? (NB - 1u - step) : step;
        uint base = bi * B;
        // The first diagonal block still lives in R and the first trailing
        // update reads R directly; later steps read the workspace.  This
        // avoids seeding the whole RHS before the loop.
        const device float* Ysrc = (step == 0u) ? Rb : Yb;

        for (uint idx = tid; idx < B * B; idx += T) {
            uint r = idx / B;
            uint c = idx - r * B;
            As[r][c] = Ab[(base + r) * N + base + c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < B * kc4; idx += T) {
            uint r = idx / kc4;
            uint c4 = (idx - r * kc4) * 4u;
            *(threadgroup float4*)&Xs[r][c4] =
                *(const device float4*)&Ysrc[(base + r) * K + col0 + c4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < KT) {
            uint c = tid;
            if (UPPER) {
                for (int i = B - 1; i >= 0; --i) {
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    uint j = uint(i) + 1u;
                    for (; j + 3u < B; j += 4u) {
                        a0 += As[i][j] * Xs[j][c];
                        a1 += As[i][j + 1u] * Xs[j + 1u][c];
                        a2 += As[i][j + 2u] * Xs[j + 2u][c];
                        a3 += As[i][j + 3u] * Xs[j + 3u][c];
                    }
                    for (; j < B; ++j) {
                        a0 += As[i][j] * Xs[j][c];
                    }
                    float acc = Xs[i][c] - ((a0 + a1) + (a2 + a3));
                    Xs[i][c] = UNIT ? acc : acc / As[i][i];
                }
            } else {
                for (uint i = 0; i < B; ++i) {
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    uint j = 0;
                    for (; j + 3u < i; j += 4u) {
                        a0 += As[i][j] * Xs[j][c];
                        a1 += As[i][j + 1u] * Xs[j + 1u][c];
                        a2 += As[i][j + 2u] * Xs[j + 2u][c];
                        a3 += As[i][j + 3u] * Xs[j + 3u][c];
                    }
                    for (; j < i; ++j) {
                        a0 += As[i][j] * Xs[j][c];
                    }
                    float acc = Xs[i][c] - ((a0 + a1) + (a2 + a3));
                    Xs[i][c] = UNIT ? acc : acc / As[i][i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < B * kc4; idx += T) {
            uint r = idx / kc4;
            uint c4 = (idx - r * kc4) * 4u;
            *(device float4*)&Yb[(base + r) * K + col0 + c4] =
                *(const threadgroup float4*)&Xs[r][c4];
        }

        // Trailing update: the classic blocked TRSM GEMM, computed in place so
        // the next block reads the already-updated rows.
        uint rows = UPPER ? base : (N - base - B);
        uint row0 = UPPER ? 0u : (base + B);
        for (uint idx = tid; ; idx += T) {
            if (idx >= rows * kc4) break;
            uint r = idx / kc4;
            uint c4 = (idx - r * kc4) * 4u;
            uint gr = row0 + r;
            const device float* Ar = Ab + gr * N + base;
            float4 acc = float4(0.0f);
            for (uint j = 0; j < B; ++j) {
                float a = Ar[j];
                float4 x = *(const threadgroup float4*)&Xs[j][c4];
                acc.x += a * x.x; acc.y += a * x.y;
                acc.z += a * x.z; acc.w += a * x.w;
            }
            float4 y = *(device float4*)&Ysrc[gr * K + col0 + c4];
            y -= acc;
            *(device float4*)&Yb[gr * K + col0 + c4] = y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


def _fused_kernel():
    from ._bridge import kernel

    return kernel("solve_triangular_fused_v2", ["A", "R"], ["Y"], _FUSED_SOLVE_SOURCE)


def _solve_left(a, b, *, upper: bool, unitriangular: bool):
    """Solve ``a @ x = b`` for contiguous batched MLX arrays.

    ``a`` is ``(batch, n, n)`` and ``b`` is ``(batch, n, k)``.  Returns an
    array shaped ``(batch, n, padded_k)`` with ``padded_k`` a multiple of
    :data:`FUSED_COLS`.
    """

    batch, n, k = b.shape
    padded_k = (k + FUSED_COLS - 1) // FUSED_COLS * FUSED_COLS
    if padded_k != k:
        b = _pad_columns(b, padded_k)

    tiles = padded_k // FUSED_COLS
    y = _fused_kernel()(
        inputs=[a, b],
        template=[
            ("N", int(n)),
            ("K", int(padded_k)),
            ("NB", int(n // BLOCK)),
            ("B", int(BLOCK)),
            ("KT", int(FUSED_COLS)),
            ("T", int(FUSED_THREADS)),
            ("UPPER", bool(upper)),
            ("UNIT", bool(unitriangular)),
        ],
        grid=(tiles * FUSED_THREADS, batch, 1),
        threadgroup=(FUSED_THREADS, 1, 1),
        output_shapes=[(batch, n, padded_k)],
        output_dtypes=[_mx().float32],
    )[0]
    return y


def solve_triangular_supported(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    upper: bool = False,
    unitriangular: bool = False,
    left: bool = True,
) -> bool:
    """Whether the Metal blocked TRSM covers this call.

    Cheap shape/dtype/device checks only.  The envelope is the measured
    winning region: MPS, contiguous FP32, ``256 <= n <= 512`` and a multiple
    of 64, matching batch dimensions, and ``batch * rhs_columns >= 1024``.
    Everywhere else torch wins, so the predicate returns ``False``.
    """

    if not metal_enabled():
        return False
    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        return False
    if A.dim() < 2 or B.dim() != A.dim():
        return False
    if A.dtype is not torch.float32 or not same_float_dtype(A, B):
        return False
    if not same_device(A, B):
        return False
    if A.device.type != "mps":
        return False
    if not A.is_contiguous() or not B.is_contiguous():
        return False
    n = A.shape[-1]
    if A.shape[-2] != n or n < 256 or n > 512 or n % ENVELOPE_BLOCK:
        return False
    if A.shape[:-2] != B.shape[:-2]:
        return False
    batch = 1
    for size in A.shape[:-2]:
        batch *= size
    if left:
        rhs_columns = B.shape[-1]
        if B.shape[-2] != n:
            return False
    else:
        rhs_columns = B.shape[-2]
        if B.shape[-1] != n:
            return False
    return rhs_columns > 0 and batch * rhs_columns >= 1024


def solve_triangular(
    A: torch.Tensor,
    B: torch.Tensor,
    *,
    upper: bool = False,
    unitriangular: bool = False,
    left: bool = True,
) -> torch.Tensor:
    """Solve a triangular system with a blocked Metal substitution.

    Equivalent to
    ``torch.linalg.solve_triangular(A, B, upper=upper, left=left,
    unitriangular=unitriangular)`` on the validated FP32 envelope.  Only the
    requested triangle of ``A`` is read; the other triangle is ignored, and a
    unit diagonal is never touched.  Inputs are never mutated.
    """

    if not solve_triangular_supported(
        A, B, upper=upper, unitriangular=unitriangular, left=left
    ):
        raise ValueError(
            "solve_triangular Metal path needs contiguous MPS FP32 operands with "
            "matching batch dimensions, a square factor with 256 <= n <= 512 and "
            "n a multiple of 64, and batch * rhs_columns >= 1024; call "
            "solve_triangular_supported first"
        )

    n = A.shape[-1]
    batch_shape = A.shape[:-2]
    batch = 1
    for size in batch_shape:
        batch *= size

    a = _reshape(to_mx(A), (batch, n, n))
    if left:
        k = B.shape[-1]
        b = _reshape(to_mx(B), (batch, n, k))
        x = _solve_left(a, b, upper=upper, unitriangular=unitriangular)[:, :, :k]
        out = _reshape(x, batch_shape + (n, k))
    else:
        k = B.shape[-2]
        b = _reshape(to_mx(B), (batch, k, n))
        # X A = B  <=>  A^T X^T = B^T, so the lower solver handles either
        # orientation without a second Metal kernel.
        at = _contiguous(_swapaxes(a, 1, 2))
        bt = _contiguous(_swapaxes(b, 1, 2))
        xt = _solve_left(at, bt, upper=not upper, unitriangular=unitriangular)[:, :, :k]
        out = _reshape(_contiguous(_swapaxes(xt, 1, 2)), batch_shape + (k, n))
    return to_torch(out, like=B)


# --- tiny MLX helpers -------------------------------------------------------
#
# Kept here instead of importing ``mlx.core`` at module scope so a host without
# MLX can still import the package; ``_bridge`` owns the lazy import.


def _mx():
    from ._bridge import mx

    return mx


def _reshape(array, shape):
    return _mx().reshape(array, shape)


def _swapaxes(array, axis1, axis2):
    return _mx().swapaxes(array, axis1, axis2)


def _contiguous(array):
    return _mx().contiguous(array)


def _pad_columns(array, width):
    mx = _mx()
    zeros = mx.zeros(array.shape[:-1] + (width - array.shape[-1],), dtype=array.dtype)
    return mx.concatenate([array, zeros], axis=-1)
