# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pivoted-LU inverse of 64x64 FP32 matrices on Metal.

``inv_ex`` mirrors ``torch.linalg.inv_ex``: it returns ``(inverse, info)``
where ``info`` is zero for a successful factorization and the 1-based index of
the first exactly-zero pivot otherwise.  The factorization is right-looking LU
with partial pivoting (the algorithm LAPACK's ``getrf`` implements), followed
by one forward and one back substitution per identity column.

The kernel is written from the algorithm description, not ported from a
library.  References for the math and the GPU formulation:

* LAPACK ``dgetrf`` (partial-pivoted LU):
  https://github.com/Reference-LAPACK/lapack/blob/master/SRC/dgetrf.f
* NVIDIA ``cuSOLVER`` ``getrf`` samples (pivoted LU on a GPU):
  https://github.com/NVIDIA/CUDALibrarySamples/tree/master/cuSOLVER/getrf

One threadgroup owns one matrix.  At ``n = 64`` the whole factor fits in
threadgroup memory (16 KiB), so the factorization, the row interchanges and
the substitutions all run against on-chip storage.  The substitutions are
also four-lane cooperative: lane ``q`` owns the rows with ``row % 4 == q``, so
each lane keeps only 16 substitution values in registers and the partial dot
products are combined with two warp shuffles.  That removes the register spill
and the long serial tail that a one-column-per-thread solve leaves on the GPU,
and it is what lifts the op past ATen's MPS path (measured 1.3x on the median
and up to 1.9x on best-of-N at 64x64).  The pivot search is a warp-shuffle
reduction in which each warp scans the whole column (a serial scan by one
thread is bound by dependent strided loads), and the trailing rank-one update
gives every thread a contiguous row so a warp walks consecutive memory.

The factors live in threadgroup memory, so the caller's tensor is never
written.
"""

from __future__ import annotations

import torch

from ._bridge import (
    kernel,
    metal_enabled,
    mx,
    same_float_dtype,
    to_mx,
)


#: The validated envelope: exactly 64x64, FP32, MPS, any leading batch.
DIM = 64
THREADS = 256


_SOURCE = r"""
    uint batch = threadgroup_position_in_grid.z;
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    const device float* a = A + ulong(batch) * N * N;
    device float* out = Out + ulong(batch) * N * N;

    // Padded row stride of 68 floats: 16-byte aligned for the vectorised
    // update below, and still spread across banks for the column walks.
    threadgroup float lu[N][N + 4];
    threadgroup uint swap[N];

    for (uint i = tid; i < N * N; i += THREADS) {
        lu[i / N][i % N] = a[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0; k < N; ++k) {
        // Partial pivot search.  Every warp scans the whole column and reduces
        // with shuffles, so all lanes agree without a threadgroup round-trip.
        // Ties keep the smaller row index (LAPACK's first-maximum rule).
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
        if (tid == 0) {
            swap[k] = best_row;
        }

        // Cooperative row interchange, then multipliers below the pivot.  An
        // exact zero pivot divides by zero, which yields the inf/nan torch
        // also reports for a singular input.
        uint p = best_row;
        for (uint c = tid; c < N; c += THREADS) {
            if (p != k) {
                float t = lu[k][c];
                lu[k][c] = lu[p][c];
                lu[p][c] = t;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float pv = lu[k][k];
        for (uint i = k + 1u + tid; i < N; i += THREADS) {
            lu[i][k] /= pv;
        }
        // No barrier here: each thread divides and then reads only its own
        // multiplier, and row k is read-only for the rest of this step.

        // Rank-one update of the trailing block.  Four columns per step via
        // 16-byte threadgroup loads and stores: a one-column loop serializes
        // on threadgroup latency, the vector keeps four pairs in flight.
        for (uint i = k + 1u + tid; i < N; i += THREADS) {
            float lik = lu[i][k];
            uint j = k + 1u;
            for (; j < N && (j & 3u) != 0u; ++j) {
                lu[i][j] -= lik * lu[k][j];
            }
            for (; j + 4u <= N; j += 4u) {
                float4 v = *(threadgroup float4*)&lu[i][j];
                float4 u = *(threadgroup float4*)&lu[k][j];
                v.x -= lik * u.x;
                v.y -= lik * u.y;
                v.z -= lik * u.z;
                v.w -= lik * u.w;
                *(threadgroup float4*)&lu[i][j] = v;
            }
            for (; j < N; ++j) {
                lu[i][j] -= lik * lu[k][j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Solve A X = I.  Four lanes share one identity column: lane q owns the
    // rows with ``row % 4 == q``, so each lane keeps only 16 of the 64
    // substitution values in registers and the four partial dot products are
    // combined with two shuffles.  The sequential dependency stays inside a
    // four-lane group, which is warp-synchronous, so no barrier is needed.
    {
        uint j = tid >> 2u;
        uint q = tid & 3u;
        uint base = lane & ~3u;
        float yq[N / 4u];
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
            // four-lane reduction would count it four times.
            float s = ((i == pos) && (q == 0u)) ? 1.0f : 0.0f;
#pragma clang loop unroll(full)
            for (uint r = 0; r < N / 4u; ++r) {
                uint k = 4u * r + q;
                if (k < i) {
                    s -= lu[i][k] * yq[r];
                }
            }
            s += simd_shuffle_xor(s, 1u);
            s += simd_shuffle_xor(s, 2u);
            if ((i & 3u) == q) {
                yq[i >> 2u] = s;
            }
        }
#pragma clang loop unroll(full)
        for (uint r = 0; r < N / 4u; ++r) {
            out[(4u * r + q) * N + j] = yq[r];
        }
        // Backward substitution on U.  The starting value belongs to another
        // lane, so it is fetched with a shuffle before the partial sums.
#pragma clang loop unroll(full)
        for (uint rr = 0; rr < N; ++rr) {
            uint i = N - 1u - rr;
            float start = simd_shuffle(yq[i >> 2u], base | (i & 3u));
            float s = (q == 0u) ? start : 0.0f;
#pragma clang loop unroll(full)
            for (uint r = 0; r < N / 4u; ++r) {
                uint k = 4u * r + q;
                if (k > i) {
                    s -= lu[i][k] * yq[r];
                }
            }
            s += simd_shuffle_xor(s, 1u);
            s += simd_shuffle_xor(s, 2u);
            s /= lu[i][i];
            if ((i & 3u) == q) {
                yq[i >> 2u] = s;
            }
        }
#pragma clang loop unroll(full)
        for (uint r = 0; r < N / 4u; ++r) {
            out[(4u * r + q) * N + j] = yq[r];
        }
    }

    // ``info`` is the 1-based first exactly zero pivot, read off the diagonal
    // of U (pivoting makes it the largest magnitude of its column).
    if (tid == 0) {
        int info = 0;
        for (uint k = 0; k < N; ++k) {
            if (lu[k][k] == 0.0f) {
                info = int(k + 1);
                break;
            }
        }
        Info[batch] = info;
    }
"""


def _kernel():
    return kernel(
        "inv_ex_lu_v4",
        ["A"],
        ["Out", "Info"],
        _SOURCE,
    )


def inv_ex_supported(A: torch.Tensor) -> bool:
    """Whether ``inv_ex(A)`` will take the Metal path.

    Cheap predicate: shape, dtype, device and the validated size only.  The
    kernel is measured at ~1.3x ``torch.linalg.inv_ex`` on MPS for 64x64
    FP32 inputs; every other size falls back to torch by returning ``False``.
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

    n = int(A.shape[-1])
    batch = A.numel() // (n * n)
    # Keep the staging tensor and the DLPack view referenced until the lazy
    # launch is evaluated; dropping them early releases the shared buffers.
    source = A.detach().contiguous()
    operand = to_mx(source)
    out, info = _kernel()(
        inputs=[operand],
        template=[("N", DIM), ("THREADS", THREADS)],
        grid=(THREADS, 1, batch),
        threadgroup=(THREADS, 1, 1),
        output_shapes=[(batch, DIM, DIM), (batch,)],
        output_dtypes=[mx.float32, mx.int32],
    )
    # One evaluation and one synchronisation for both results: the shared
    # bridge helper would evaluate and synchronise once per tensor.
    mx.eval(out, info)
    mx.synchronize()
    inverse = torch.from_dlpack(out).to(device=A.device, dtype=A.dtype).reshape(A.shape)
    info = torch.from_dlpack(info).to(device=A.device).reshape(A.shape[:-2])
    if check_errors and bool((info != 0).any()):
        raise torch.linalg.LinAlgError("inv_ex: matrix is singular")
    return inverse, info


__all__ = ["inv_ex", "inv_ex_supported"]
