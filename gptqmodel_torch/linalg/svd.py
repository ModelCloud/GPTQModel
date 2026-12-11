# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Thin SVD of a dense FP32 matrix on Metal by one-sided Jacobi.

One-sided (Hestenes) Jacobi orthogonalizes the columns of ``A`` with a
sequence of plane rotations.  For a pair of columns ``p`` and ``q`` the
rotation is chosen from their Gram entries ``alpha = p.p``, ``beta = q.q``
and ``gamma = p.q`` so that the rotated pair is orthogonal; after a sweep of
all column pairs the columns are mutually orthogonal and ``B = A V`` has
``||B[:, j]|| = sigma_j``.  The thin factors follow as ``U = B S^-1`` and
``Vh = S^-1 U^T A``.  The latter is one exact-FP32 GEMM, which is why the
Jacobi sweep only has to touch ``B`` and not an accumulator ``V``.

The whole ``n x m`` working matrix is staged in threadgroup memory.  That is
what makes the kernel latency-bound rather than memory-bound: an Apple GPU
threadgroup may hold at most 32 KiB, so the validated envelope is the set of
shapes where ``4 * m * n <= 32768`` (``n = 64`` and ``m`` in 64, 96, 128).
Above that the working set no longer fits and the kernel loses to the native
``torch.linalg.svd`` path, so those shapes are reported unsupported.

Design references (clean-room implementation from the described math):

* G. H. Golub, C. F. Van Loan, *Matrix Computations*, 4th ed., sec. 8.6
  (one-sided Jacobi SVD and the ``U = B S^-1`` recovery).
* M. Bečka, G. Okša, M. Vajteršic, "A hierarchically blocked Jacobi SVD
  algorithm for single and multiple graphics processing units",
  arXiv:1401.2720, https://arxiv.org/abs/1401.2720 (GPU Jacobi sweep and
  parallel pair ordering).
* MAGMA (BSD-3-Clause), https://github.com/icl-utk-edu/magma, and NVIDIA
  cuSOLVER, for the public design of GPU SVD factorizations.

The rotation order is the round-robin schedule: round ``r`` pairs column
``r`` with ``n - 1`` and pairs ``(r + d, r - d)`` for ``d = 1 .. n/2 - 1``
(indices modulo ``n - 1``).  Every round is a perfect matching, so all of its
pairs are disjoint and one threadgroup can update them in parallel between
barriers.

Only FP32, 2-D, MPS operands with ``m >= n``, ``n == 64``, ``m`` a multiple
of 32 and ``4 * m * n <= 32768`` are handled, and only with
``full_matrices=False``.  ``full_matrices=True`` would need an orthonormal
completion of ``U`` and is not implemented.  The right factor is recovered as
``Vh = S^-1 U^T A``, so the validated accuracy regime is full-rank,
well-conditioned matrices.
"""

from __future__ import annotations

import torch

from ._bridge import (
    aligned,
    kernel,
    matrix_ok,
    metal_enabled,
    mx,
    same_float_dtype,
    to_mx,
    to_torch,
)
from .gemm import fp32_gemm


#: Smallest supported dimension; the threadgroup tile assumes at least a tile.
MIN_DIM = 64

#: Apple GPU threadgroup memory budget.  ``4 * m * n`` must fit.
MAX_STAGE_BYTES = 32768

#: Fixed sweep count.  One-sided Jacobi reaches FP32 accuracy in well under
#: this for the supported shapes; a fixed count keeps the kernel deterministic
#: and lets the working matrix use the whole threadgroup budget.
SWEEPS = 8


_SOURCE = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid >> 5;
    uint lane = tid & 31u;

    // The working matrix B = A V lives entirely in threadgroup memory.  B is
    // stored transposed (n rows of m), so a column pair is two contiguous
    // rows and the per-lane strided loop below coalesces.
    threadgroup float Bts[N * M];
    for (uint idx = tid; idx < N * M; idx += 1024u) {
        uint j = idx / M;
        uint i = idx % M;
        float v = A[i * N + j];
        Bts[idx] = v;
        At[idx] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint rounds = N - 1u;
    uint pairs = N / 2u;
    uint chunks = (pairs + 31u) / 32u;
    for (uint sweep = 0; sweep < SWEEPS; ++sweep) {
        for (uint r = 0; r < rounds; ++r) {
            for (uint ck = 0; ck < chunks; ++ck) {
                uint pid = sg + ck * 32u;
                if (pid < pairs) {
                    uint p, q;
                    if (pid == 0u) {
                        p = r;
                        q = N - 1u;
                    } else {
                        uint d = pid;
                        p = (r + d) % (N - 1u);
                        q = (r + (N - 1u) - d) % (N - 1u);
                    }
                    float a = 0.0f, b = 0.0f, g = 0.0f;
                    for (uint i = lane; i < M; i += 32u) {
                        float x = Bts[p * M + i];
                        float y = Bts[q * M + i];
                        a += x * x;
                        b += y * y;
                        g += x * y;
                    }
                    a = simd_sum(a);
                    b = simd_sum(b);
                    g = simd_sum(g);
                    float denom = sqrt(a * b);
                    if (denom > 0.0f && fabs(g) > 1e-6f * denom) {
                        // Smaller root of t^2 + 2 zeta t - 1 = 0, which is the
                        // rotation that annihilates gamma with |t| <= 1.
                        float zeta = (b - a) / (2.0f * g);
                        float az = fabs(zeta);
                        float t = (zeta >= 0.0f)
                            ? 1.0f / (az + sqrt(1.0f + zeta * zeta))
                            : -1.0f / (az + sqrt(1.0f + zeta * zeta));
                        float c = 1.0f / sqrt(1.0f + t * t);
                        float s = c * t;
                        for (uint i = lane; i < M; i += 32u) {
                            float x = Bts[p * M + i];
                            float y = Bts[q * M + i];
                            Bts[p * M + i] = c * x - s * y;
                            Bts[q * M + i] = s * x + c * y;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Singular values are the column norms of B.
    for (uint base = 0u; base < N; base += 32u) {
        uint col = base + sg;
        if (col < N) {
            float a = 0.0f;
            for (uint i = lane; i < M; i += 32u) {
                float x = Bts[col * M + i];
                a += x * x;
            }
            a = simd_sum(a);
            float sv = sqrt(a);
            if (lane == 0u) {
                S[col] = sv;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    // Sort singular values descending and keep the column permutation, so U is
    // written directly in sorted order and the caller needs no argsort pass.
    if (tid == 0u) {
        for (uint i = 0u; i < N; ++i) {
            Perm[i] = int(i);
        }
        for (uint i = 0u; i < N; ++i) {
            uint best = i;
            float best_value = S[i];
            for (uint j = i + 1u; j < N; ++j) {
                if (S[j] > best_value) {
                    best = j;
                    best_value = S[j];
                }
            }
            if (best != i) {
                float tmp = S[i];
                S[i] = S[best];
                S[best] = tmp;
                int p = Perm[i];
                Perm[i] = Perm[best];
                Perm[best] = p;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

    // U is the normalized B, written in descending singular-value order.
    for (uint base = 0u; base < N; base += 32u) {
        uint k = base + sg;
        if (k < N) {
            uint col = uint(Perm[k]);
            float sv = S[k];
            float inv = (sv > 0.0f) ? 1.0f / sv : 0.0f;
            for (uint i = lane; i < M; i += 32u) {
                U[i * N + k] = Bts[col * M + i] * inv;
            }
        }
    }
"""


def _svd_kernel():
    return kernel("svd_jacobi_v2", ["A"], ["U", "S", "At", "Perm"], _SOURCE)


def _staged_bytes(m: int, n: int) -> int:
    return m * n * 4


def svd_supported(matrix: torch.Tensor, *, full_matrices: bool = True) -> bool:
    """Whether :func:`svd` handles ``matrix`` on the Metal path.

    Only the thin factorization is implemented, so ``full_matrices=True`` is
    always unsupported.  The staged working set must fit in 32 KiB of
    threadgroup memory, which limits ``n`` to 64 and ``m`` to 128 here.
    """

    if full_matrices or not metal_enabled() or not torch.is_tensor(matrix):
        return False
    if matrix.device.type != "mps" or not same_float_dtype(matrix):
        return False
    if matrix.dtype is not torch.float32:
        return False
    if not matrix_ok(matrix, dims=2):
        return False
    m, n = int(matrix.shape[0]), int(matrix.shape[1])
    if m < n or n != MIN_DIM or not aligned(m, 32):
        return False
    return _staged_bytes(m, n) <= MAX_STAGE_BYTES


def svd(matrix: torch.Tensor, *, full_matrices: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(U, S, Vh)`` with ``matrix = U @ diag(S) @ Vh``.

    Thin SVD (``full_matrices=False``): ``U`` is ``m x n``, ``S`` is ``n`` and
    ``Vh`` is ``n x n``.  Singular values are sorted in descending order.
    Raises ``ValueError`` outside :func:`svd_supported`.
    """

    if not svd_supported(matrix, full_matrices=full_matrices):
        raise ValueError(
            "Metal svd needs a 2-D FP32 MPS matrix with m >= n, n == 64, m a "
            "multiple of 32 and 4*m*n <= 32768, and full_matrices=False"
        )

    m, n = int(matrix.shape[0]), int(matrix.shape[1])
    a = to_mx(matrix)
    U, S, At, _ = _svd_kernel()(
        inputs=[a],
        template=[("M", m), ("N", n), ("SWEEPS", SWEEPS)],
        grid=(1024, 1, 1),
        threadgroup=(1024, 1, 1),
        output_shapes=[(m, n), (n,), (n, m), (n,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.int32],
    )

    # Vh = S^-1 U^T A.  At is A^T, so fp32_gemm(At, U) = A^T U and the
    # transpose plus row scaling recovers Vh without accumulating it during
    # the sweeps.
    gram = fp32_gemm(At, U)
    inv = mx.where(S > 0, 1.0 / S, mx.zeros_like(S))
    vh = mx.transpose(gram) * inv[:, None]

    u = to_torch(U, like=matrix)
    s = to_torch(S, like=matrix)
    vh = to_torch(mx.contiguous(vh), like=matrix)
    return u, s, vh


__all__ = ["svd", "svd_supported"]
