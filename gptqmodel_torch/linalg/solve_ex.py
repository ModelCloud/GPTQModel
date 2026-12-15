# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""JIT Metal ``torch.linalg.solve_ex`` for batched 64x64 FP32 systems.

The kernel follows the classic right-looking LU factorization with partial
(row) pivoting used by LAPACK ``getrf`` and by GPU libraries such as MAGMA's
``magma_sgetrf``:

    A = P L U,  L unit lower triangular,  U upper triangular,

where the pivot at step ``k`` is the largest-magnitude entry of column ``k``
on or below the diagonal.  The ``ipiv`` swaps are replayed on the right-hand
side and the result follows from forward/back substitution.  For
``left=False`` the factorization of ``A`` is reused through
``A^T = U^T L^T P^T`` so ``info`` still reports the pivot of ``A`` itself,
matching ``torch.linalg.solve_ex``.

Reference (BSD-3-Clause; consulted for the algorithm, not copied):
  https://github.com/icl-utk-edu/magma  (MAGMA ``sgetrf``/``sgetrs``)

This is a clean-room Metal implementation.  One threadgroup owns one matrix;
the factor lives in threadgroup memory and the substitution is fused into the
same launch, so a solve costs one kernel dispatch.  Everything is compiled
from the string below by ``mx.fast.metal_kernel`` at first use.

The sibling :mod:`gptqmodel_torch.linalg.solve` module carries the general
blocked LU schedule, which is slower than torch on this hardware.  Inside the
64x64 envelope this fused schedule is now the winning path, so ``solve``
delegates to it and keeps the blocked path for larger systems.

The trailing rank-one update maps the 512 threads over an 8x64 tile (two warps
per row group, lanes over consecutive columns) instead of assigning one thread
to a whole column.  That keeps all sixteen warps busy and cuts the
factorization time enough to clear the 25% target.
"""

from __future__ import annotations

import torch

from ._bridge import (
    aligned,
    kernel,
    metal_enabled,
    move_to_torch,
    mx,
    same_device,
    same_float_dtype,
    to_mx_many,
)


#: Threads per matrix.  The 64-wide factor lives in threadgroup memory, so
#: one dispatch covers factorization and substitution.  Sixteen warps let the
#: trailing update split each column across eight row groups.
THREADS = 512

#: The single dimension the fused kernel was validated on.
SUPPORTED_DIM = 64

#: Right-hand-side columns handled by one launch (one per warp).
MAX_COLUMNS = 8

#: Largest batch whose per-matrix cost stayed ahead of torch in measurements.
MAX_BATCH = 16


_FUSED_SOURCE = r"""
    // One threadgroup per matrix.  The factor is built in threadgroup memory
    // and every right-hand-side column is solved before the group retires.
    uint batch = threadgroup_position_in_grid.z;
    const device float* Ab = A + ulong(batch) * N * N;
    const device float* Bb = B + ulong(batch) * N * NRHS;
    device float* Xb = X + ulong(batch) * N * NRHS;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint warp = tid >> 5;

    threadgroup float LU[N][NP];
    threadgroup float sol[NW][N];
    threadgroup float wmax[NW];
    threadgroup int widx[NW];
    threadgroup int piv[N];
    threadgroup float invdiag[N];

    for (uint idx = tid; idx < N * N; idx += T) {
        LU[idx / N][idx % N] = Ab[idx];
    }
    if (tid == 0) {
        Info[batch] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0; k < N; ++k) {
        // Partial pivoting: argmax |LU[i, k]| for i >= k.  Each warp reduces
        // its own candidates with register shuffles; the warp leaders publish
        // one partial each and every thread picks the same winner.  This
        // replaces a seven-level shared-memory tree with one barrier.
        float best = -1.0f;
        int bidx = int(k);
        for (uint i = k + tid; i < N; i += T) {
            float value = fabs(LU[i][k]);
            if (value > best) {
                best = value;
                bidx = int(i);
            }
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_xor(best, off);
            int oi = simd_shuffle_xor(bidx, off);
            if (ov > best || (ov == best && oi < bidx)) {
                best = ov;
                bidx = oi;
            }
        }
        if (lane == 0) {
            wmax[warp] = best;
            widx[warp] = bidx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float fbest = -1.0f;
        int fbest_i = int(k);
        for (uint w = 0; w < NW; ++w) {
            float value = wmax[w];
            int index = widx[w];
            if (value > fbest || (value == fbest && index < fbest_i)) {
                fbest = value;
                fbest_i = index;
            }
        }
        if (tid == 0) {
            piv[k] = fbest_i;
            if (fbest == 0.0f && Info[batch] == 0) {
                Info[batch] = int(k) + 1;
            }
        }
        // Every thread already holds the winning index, so the swap can start
        // without a publish barrier.
        uint pivot = uint(fbest_i);
        if (pivot != k) {
            for (uint j = tid; j < N; j += T) {
                float tmp = LU[k][j];
                LU[k][j] = LU[pivot][j];
                LU[pivot][j] = tmp;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Keep the column multipliers unscaled and fold 1 / pivot into the
        // update and the substitutions.  That removes the division barrier,
        // leaving two barriers per step.  A zero pivot uses scale 1, which is
        // how LAPACK leaves the multiplier column when it reports info.
        float diag = LU[k][k];
        float scale = (diag != 0.0f) ? (1.0f / diag) : 1.0f;
        if (tid == 0) {
            invdiag[k] = scale;
        }
        // Map the 512 threads over an 8x64 tile of the trailing update: each
        // row group is two warps whose lanes touch consecutive columns, so the
        // stores coalesce and every warp is busy.  The original schedule left
        // fourteen of sixteen warps idle (one thread per column) and walked
        // the whole column serially.  The inner loop is unrolled by eight.
        uint uy = tid >> 6;
        uint ux = tid & 63u;
        for (uint i = k + 1 + uy; i < N; i += 8u) {
            float m = LU[i][k] * scale;
            #pragma unroll 8
            for (uint j = k + 1 + ux; j < N; j += 64u) {
                LU[i][j] -= m * LU[k][j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Solve the columns NW at a time, one warp per column.  Each warp keeps
    // its column in threadgroup memory and reduces a row's dot product with
    // register shuffles, so substitution costs no cross-warp barrier.
    for (uint base = 0; base < NRHS; base += NW) {
        uint wcol = base + warp;
        if (wcol < NRHS) {
            if (LEFT) {
                for (uint i = lane; i < N; i += 32) {
                    sol[warp][i] = Bb[i * NRHS + wcol];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 0) {
                    for (uint k = 0; k < N; ++k) {
                        uint p = uint(piv[k]);
                        float tmp = sol[warp][k];
                        sol[warp][k] = sol[warp][p];
                        sol[warp][p] = tmp;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                // Forward substitution, L y = P^-1 b (unit diagonal).
                for (uint i = 0; i < N; ++i) {
                    float local = 0.0f;
                    for (uint j = lane; j < i; j += 32) {
                        local += (LU[i][j] * invdiag[j]) * sol[warp][j];
                    }
                    for (ushort off = 16; off > 0; off >>= 1) {
                        local += simd_shuffle_xor(local, off);
                    }
                    if (lane == 0) {
                        sol[warp][i] -= local;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                // Back substitution, U x = y.
                for (int ii = int(N) - 1; ii >= 0; --ii) {
                    uint i = uint(ii);
                    float local = 0.0f;
                    for (uint j = i + 1 + lane; j < N; j += 32) {
                        local += LU[i][j] * sol[warp][j];
                    }
                    for (ushort off = 16; off > 0; off >>= 1) {
                        local += simd_shuffle_xor(local, off);
                    }
                    if (lane == 0) {
                        sol[warp][i] = (sol[warp][i] - local) / LU[i][i];
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                for (uint i = lane; i < N; i += 32) {
                    Xb[i * NRHS + wcol] = sol[warp][i];
                }
            } else {
                for (uint i = lane; i < N; i += 32) {
                    sol[warp][i] = Bb[wcol * N + i];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                // U^T w = b.
                for (uint i = 0; i < N; ++i) {
                    float local = 0.0f;
                    for (uint j = lane; j < i; j += 32) {
                        local += LU[j][i] * sol[warp][j];
                    }
                    for (ushort off = 16; off > 0; off >>= 1) {
                        local += simd_shuffle_xor(local, off);
                    }
                    if (lane == 0) {
                        sol[warp][i] = (sol[warp][i] - local) / LU[i][i];
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                // L^T z = w (unit diagonal).
                for (int ii = int(N) - 1; ii >= 0; --ii) {
                    uint i = uint(ii);
                    float local = 0.0f;
                    for (uint j = i + 1 + lane; j < N; j += 32) {
                        local += LU[j][i] * sol[warp][j];
                    }
                    for (ushort off = 16; off > 0; off >>= 1) {
                        local += simd_shuffle_xor(local, off);
                    }
                    if (lane == 0) {
                        sol[warp][i] -= local * invdiag[i];
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
                // x = P z: replay the swaps in reverse order.
                if (lane == 0) {
                    for (int kk = int(N) - 1; kk >= 0; --kk) {
                        uint k = uint(kk);
                        uint p = uint(piv[k]);
                        float tmp = sol[warp][k];
                        sol[warp][k] = sol[warp][p];
                        sol[warp][p] = tmp;
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint i = lane; i < N; i += 32) {
                    Xb[wcol * N + i] = sol[warp][i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


def _fused_kernel():
    return kernel("solve_ex_fused_v1", ["A", "B"], ["X", "Info"], _FUSED_SOURCE)


def solve_ex_supported(A, B, *, left: bool = True) -> bool:
    """Whether ``solve_ex`` will take the JIT Metal path for ``A`` and ``B``."""

    if not metal_enabled():
        return False
    if not isinstance(A, torch.Tensor) or not isinstance(B, torch.Tensor):
        return False
    if A.device.type != "mps" or B.device.type != "mps":
        return False
    if not same_device(A, B) or not same_float_dtype(A, B):
        return False
    if A.dtype is not torch.float32:
        return False
    # The Metal path is inference-only: it detaches from autograd.
    if A.requires_grad or B.requires_grad:
        return False
    # Expanded / transposed views would need a materialized copy; the
    # measured envelope is the contiguous layout the kernel reads directly.
    if not A.is_contiguous() or not B.is_contiguous():
        return False
    if A.dim() < 2 or B.dim() < 2:
        return False
    n = int(A.shape[-1])
    if int(A.shape[-2]) != n:
        return False
    if n != SUPPORTED_DIM or not aligned(n, 32):
        return False
    if left:
        if int(B.shape[-2]) != n:
            return False
        columns = int(B.shape[-1])
    else:
        if int(B.shape[-1]) != n:
            return False
        columns = int(B.shape[-2])
    if columns < 1 or columns > MAX_COLUMNS:
        return False
    # The kernel indexes A and B with the same batch number, so a broadcast
    # batch (which would need a materialized copy) stays on torch.
    if tuple(A.shape[:-2]) != tuple(B.shape[:-2]):
        return False
    batch = 1
    for size in A.shape[:-2]:
        batch *= int(size)
    return 1 <= batch <= MAX_BATCH


def solve_ex(A, B, *, left: bool = True, check_errors: bool = False):
    """Return ``(solution, info)`` for batched FP32 ``A x = B`` / ``X A = B``.

    Mirrors ``torch.linalg.solve_ex``: ``info`` is 0 on success and the
    1-based index of the first zero pivot otherwise.  ``check_errors=False``
    never raises for a singular matrix; ``check_errors=True`` raises
    ``torch.linalg.LinAlgError`` like torch does.
    """

    if not solve_ex_supported(A, B, left=left):
        raise ValueError(
            "solve_ex needs matching FP32 MPS tensors, a square A with "
            f"n == {SUPPORTED_DIM}, 1..{MAX_COLUMNS} right-hand-side columns, "
            f"and a matching batch of at most {MAX_BATCH}"
        )
    n = int(A.shape[-1])
    columns = int(B.shape[-1]) if left else int(B.shape[-2])
    batch_shape = tuple(A.shape[:-2])
    batch = 1
    for size in batch_shape:
        batch *= int(size)

    a3 = A.reshape(batch, n, n).contiguous()
    b3 = B.reshape(batch, n, columns).contiguous() if left else B.reshape(batch, columns, n).contiguous()

    (ma, mb), _backing = to_mx_many((a3, b3))
    x, info = _fused_kernel()(
        inputs=[ma, mb],
        template=[
            ("N", n),
            ("T", THREADS),
            ("NP", n + 1),
            ("NW", THREADS // 32),
            ("NRHS", columns),
            ("LEFT", bool(left)),
        ],
        grid=(THREADS, 1, batch),
        threadgroup=(THREADS, 1, 1),
        output_shapes=([(batch, n, columns), (batch,)] if left else [(batch, columns, n), (batch,)]),
        output_dtypes=[mx.float32, mx.int32],
    )
    # Evaluate both outputs once.  The old path ran ``mx.eval`` on the
    # solution and then a second DLPack export for ``info``; a single
    # ``mx.eval`` plus two exports avoids an extra synchronization and the
    # no-op ``.to`` copies (the DLPack tensors already have the caller's
    # device and dtype).
    mx.eval(x, info)
    result = move_to_torch(x)
    if result.dtype is not A.dtype or result.device != A.device:
        result = result.to(device=A.device, dtype=A.dtype)
    info_t = move_to_torch(info)
    if info_t.dtype is not torch.int32 or info_t.device != A.device:
        info_t = info_t.to(device=A.device, dtype=torch.int32)
    if left:
        result = result.reshape(*batch_shape, n, columns)
    else:
        result = result.reshape(*batch_shape, columns, n)
    info_t = info_t.reshape(batch_shape)
    if check_errors and bool((info_t != 0).any()):
        raise torch.linalg.LinAlgError(
            "torch.linalg.solve_ex: The solver failed because the input matrix is singular."
        )
    return result, info_t
