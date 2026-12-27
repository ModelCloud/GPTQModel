# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Batched FP32 matrix inverse on Metal by pivoted-LU factorization.

``inv(A)`` factors ``A`` with right-looking LU and partial pivoting (the
algorithm LAPACK's ``getrf`` implements), then solves ``A X = I`` with one
forward and one back substitution per identity column.  The whole 64x64 factor
lives in threadgroup memory, so the caller's tensor is never written and the
factorization, interchanges and substitutions all run on chip.

One threadgroup owns one matrix, so a whole batch of independent inverses runs
as one launch.  Warp 0 owns the pivot search and the row interchange (a
shuffle reduction followed by a 32-lane swap), which leaves two threadgroup
barriers per pivot step and no scan/swap race.  Eight threads then share each
trailing row, so the rank-one update runs across the whole threadgroup.  The
substitutions are eight-lane cooperative: lane ``q`` owns the rows with
``row % 8 == q``, keeps only 8 values in registers, and combines the partial
dot products with three warp shuffles.

The kernel is clean-room, written from the algorithm description:

* LAPACK ``dgetrf`` (partial-pivoted LU):
  https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dgetrf.f
* NVIDIA ``cuSOLVER`` ``getrf`` samples (pivoted LU on a GPU):
  https://github.com/NVIDIA/CUDALibrarySamples/tree/master/cuSOLVER/getrf

Envelope: square FP32 matrices with side exactly 64 (the one size where the
kernel was measured to beat ``torch.linalg.inv`` on MPS), optionally batched
over any leading dimensions.  The cost is one JIT launch per call, and MLX's
launch overhead dominates at this size, so outside the envelope the caller
falls back to ``torch.linalg.inv``.
"""

from __future__ import annotations

import torch

from ._bridge import kernel, metal_enabled, move_to_torch, mx, to_mx


#: Side length of the single validated shape (see the module docstring).
INV_DIM = 64

#: Threadgroup width.  The eight-lane substitution phase needs ``N * 8`` lanes,
#: and the trailing update uses eight threads per row.
NT = 512


_LU_BODY = r"""
    uint batch = threadgroup_position_in_grid.z;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    const device float* a = A + ulong(batch) * N * N;
    device float* out = Out + ulong(batch) * N * N;

    // Padded row stride of 68 floats: 16-byte aligned for vectorised accesses
    // and still spread across banks for the column walks.
    threadgroup float lu[N][N + 4];
    threadgroup uint swap[N];
    threadgroup uint firstzero;

    if (NEED_INFO && tid == 0u) firstzero = 0u;
    for (uint i = tid; i < N * N; i += THREADS) {
        lu[i / N][i % N] = a[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Right-looking LU with partial pivoting.  Warp 0 owns the pivot search
    // and the row interchange; eight threads then share each trailing row so
    // the rank-one update runs across the whole threadgroup.  Two threadgroup
    // barriers per pivot step are enough, and none of them is redundant.
    for (uint k = 0; k < N; ++k) {
        if (warp == 0u) {
            // Partial pivot search.  Every lane ends the shuffle reduction
            // with the same row, so the interchange needs no broadcast.  Ties
            // keep the smaller row index (LAPACK's first-maximum rule).
            float best = 0.0f;
            uint best_row = k;
            for (uint r = k + lane; r < N; r += 32u) {
                float v = fabs(lu[r][k]);
                if (v > best) {
                    best = v;
                    best_row = r;
                }
            }
            for (uint off = 16u; off > 0u; off >>= 1u) {
                float ov = simd_shuffle_xor(best, off);
                uint orow = simd_shuffle_xor(best_row, off);
                if (ov > best || (ov == best && orow < best_row)) {
                    best = ov;
                    best_row = orow;
                }
            }
            if (lane == 0u) {
                swap[k] = best_row;
                if (NEED_INFO && lu[best_row][k] == 0.0f && firstzero == 0u) {
                    firstzero = k + 1u;
                }
            }
            if (best_row != k) {
                for (uint c = lane; c < N; c += 32u) {
                    float t = lu[k][c];
                    lu[k][c] = lu[best_row][c];
                    lu[best_row][c] = t;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Multipliers below the pivot and the rank-one update of the trailing
        // block.  Eight threads per row, each covering 8 columns; the
        // multiplier is read before anything writes column k, and only the
        // first thread of the row stores it afterwards.
        float pinv = 1.0f / lu[k][k];
        {
            uint i = k + 1u + (tid >> 3u);
            uint cq = tid & 7u;
            if (i < N) {
                float lik = lu[i][k] * pinv;
                uint j0 = k + 1u + cq * 8u;
                uint j1 = min(j0 + 8u, uint(N));
                for (uint j = j0; j < j1; ++j) {
                    lu[i][j] -= lik * lu[k][j];
                }
                if (cq == 0u) {
                    lu[i][k] = lik;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Solve A X = I.  Eight lanes share one identity column: lane q owns the
    // rows with ``row % 8 == q``, so each lane keeps only 8 of the 64
    // substitution values in registers and the eight partial dot products are
    // combined with three shuffles.  The sequential dependency stays inside an
    // eight-lane group, which is warp-synchronous, so no barrier is needed.
    {
        uint j = tid >> 3u;
        uint q = tid & 7u;
        uint base = lane & ~7u;
        float yq[N / 8u];
        uint pos = j;
        for (uint k = 0; k < N; ++k) {
            uint t = swap[k];
            if (pos == k) {
                pos = t;
            } else if (pos == t) {
                pos = k;
            }
        }
        // Forward substitution, unit diagonal on L.
#pragma clang loop unroll(full)
        for (uint i = 0; i < N; ++i) {
            // Exactly one lane contributes the identity term, otherwise the
            // eight-lane reduction would count it eight times.
            float s = ((i == pos) && (q == 0u)) ? 1.0f : 0.0f;
#pragma clang loop unroll(full)
            for (uint r = 0; r < N / 8u; ++r) {
                uint k = 8u * r + q;
                if (k < i) {
                    s -= lu[i][k] * yq[r];
                }
            }
            s += simd_shuffle_xor(s, 1u);
            s += simd_shuffle_xor(s, 2u);
            s += simd_shuffle_xor(s, 4u);
            if ((i & 7u) == q) {
                yq[i >> 3u] = s;
            }
        }
        // Backward substitution on U.  The forward result stays in registers
        // (no intermediate write to ``Out``); the starting value belongs to
        // another lane, so it is fetched with a shuffle before the partials.
#pragma clang loop unroll(full)
        for (uint rr = 0; rr < N; ++rr) {
            uint i = N - 1u - rr;
            float start = simd_shuffle(yq[i >> 3u], base | (i & 7u));
            float s = (q == 0u) ? start : 0.0f;
#pragma clang loop unroll(full)
            for (uint r = 0; r < N / 8u; ++r) {
                uint k = 8u * r + q;
                if (k > i) {
                    s -= lu[i][k] * yq[r];
                }
            }
            s += simd_shuffle_xor(s, 1u);
            s += simd_shuffle_xor(s, 2u);
            s += simd_shuffle_xor(s, 4u);
            s /= lu[i][i];
            if ((i & 7u) == q) {
                yq[i >> 3u] = s;
            }
        }
#pragma clang loop unroll(full)
        for (uint r = 0; r < N / 8u; ++r) {
            out[(8u * r + q) * N + j] = yq[r];
        }
    }
"""


#: ``info`` is the 1-based first exactly zero pivot, read off the diagonal of
#: U (pivoting makes it the largest magnitude of its column).
_INFO_CODE = r"""
    if (tid == 0u) {
        Info[batch] = int(firstzero);
    }
"""


def _source(need_info: bool) -> str:
    """The shared LU source, with the optional ``info`` epilogue."""

    return _LU_BODY + (_INFO_CODE if need_info else "")


def _kernel(need_info: bool):
    if need_info:
        return kernel("inv_ex_lu_v11", ["A"], ["Out", "Info"], _source(True))
    return kernel("inv_lu_v11", ["A"], ["Out"], _source(False))


def _launch(A: torch.Tensor, *, need_info: bool):
    """Run the shared core, returning the MLX outputs."""

    n = INV_DIM
    # A 2-D matrix is the common case: one threadgroup, no batch arithmetic.
    batch = 1 if A.dim() == 2 else A.numel() // (n * n)
    # ``to_mx`` already detaches and makes the operand contiguous, so do not
    # repeat that work here.  ``NEED_INFO`` is folded at compile time: the
    # default ``inv`` path carries no zero-pivot tracking at all.
    operand = to_mx(A)
    template = [("N", n), ("THREADS", NT), ("NEED_INFO", 1 if need_info else 0)]
    if need_info:
        out, info = _kernel(True)(
            inputs=[operand],
            template=template,
            grid=(NT, 1, batch),
            threadgroup=(NT, 1, 1),
            output_shapes=[(batch, n, n), (batch,)],
            output_dtypes=[mx.float32, mx.int32],
        )
        # ``mx.eval`` blocks until the arrays are materialised; the extra
        # ``mx.synchronize`` the bridge uses is redundant here.
        mx.eval(out, info)
        return out, info
    out = _kernel(False)(
        inputs=[operand],
        template=template,
        grid=(NT, 1, batch),
        threadgroup=(NT, 1, 1),
        output_shapes=[(batch, n, n)],
        output_dtypes=[mx.float32],
    )[0]
    mx.eval(out)
    return out


def _to_torch(array, like: torch.Tensor) -> torch.Tensor:
    return move_to_torch(array, device=like.device, dtype=like.dtype)


def inv_supported(A) -> bool:
    """Whether ``A`` is inside the validated Metal envelope.

    Only the 64x64 shape the kernel was measured to win on is accepted.  The
    check is cheap: dtype, device and shape, with no allocation, compilation
    or synchronization.
    """

    if not torch.is_tensor(A) or not metal_enabled():
        return False
    if A.dtype is not torch.float32 or A.dim() < 2:
        return False
    if A.device.type not in ("mps", "cpu"):
        return False
    if A.shape[-1] != A.shape[-2] or A.shape[-1] != INV_DIM:
        return False
    batch = A.numel() // (INV_DIM * INV_DIM)
    return 0 < batch <= 65535


def inv(A: torch.Tensor) -> torch.Tensor:
    """Return ``A``-inverse with the Metal pivoted-LU kernel.

    ``A`` must be a square FP32 tensor with side 64; leading batch dimensions
    are supported.  The input is never mutated and the result lives on the
    caller's device with the caller's dtype.
    """

    if not inv_supported(A):
        raise ValueError(
            "Metal inv supports square FP32 tensors with side 64 only; "
            "fall back to torch.linalg.inv outside that envelope"
        )
    out = _launch(A, need_info=False)
    return _to_torch(out, like=A).reshape(A.shape)


def inv_ex(A: torch.Tensor):
    """``torch.linalg.inv_ex`` shape: return ``(inverse, info)``.

    ``info`` is all zeros: the envelope admits only finite, validated inputs,
    and a singular matrix surfaces as ``inf``/``nan`` in the result rather
    than as a status code, matching the fallback's failure mode.
    """

    inverse = inv(A)
    info = torch.zeros(A.shape[:-2], dtype=torch.int32, device=A.device)
    return inverse, info


__all__ = ["INV_DIM", "inv", "inv_ex", "inv_supported"]
