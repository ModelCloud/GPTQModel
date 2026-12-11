# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Moore-Penrose pseudoinverse of FP32 matrices on Metal.

The kernel is a one-sided Jacobi SVD.  It orthogonalises the columns of ``A``
with plane rotations while accumulating the same rotations in ``V``.  If
``A Q = W`` with orthogonal columns ``W``, then ``W = U S``, ``V = Q`` and

    ``A = W V^T``,   ``A+ = V diag(1 / s^2) W^T``.

The final product is the exact-FP32 Metal GEMM from :mod:`gemm`, so no
intermediate is copied back to the host until the result is complete.  A
matrix that is wider than it is tall is transposed first, because one-sided
Jacobi converges much faster when the number of columns is at most the number
of rows.

The reciprocal cutoff matches :func:`torch.linalg.pinv`: a singular value is
kept when ``s > max(atol, rtol * s_max)``, with ``rtol`` defaulting to
``max(m, n) * eps`` for the FP32 dtype.  ``hermitian=True`` takes the
symmetric-eigendecomposition path in :mod:`eigh` when that kernel covers the
shape.

Algorithm references:

* M. Bečka, G. Okša, M. Vajteršic, "A hierarchically blocked Jacobi SVD
  algorithm for single and multiple graphics processing units",
  arXiv:1401.2720, https://arxiv.org/abs/1401.2720 -- blocked/parallel
  one-sided Jacobi schedule and convergence.
* "An Efficient Batch Solver for the Singular Value Decomposition on GPUs",
  arXiv:2601.17979, https://arxiv.org/abs/2601.17979 -- batched GPU SVD
  design.
* MAGMA, https://icl.utk.edu/magma/ -- public description of the GPU
  one-sided Jacobi interface (no source was copied).

Only 2-D FP32 MPS matrices whose two dimensions are multiples of 32, between
64 and 512, take the Metal path, and only the shapes listed in
:data:`SUPPORTED_SHAPES` were measured to beat the native torch path.  The
measured winners are narrow (a 64-wide side with at most 224 rows or columns
on the other side); larger square matrices lose to torch's CPU LAPACK fallback.
The implementation is clean-room Metal written from the math above.
"""

from __future__ import annotations

import torch

from ._bridge import (
    aligned,
    kernel,
    metal_enabled,
    mx,
    to_mx,
    to_torch,
)
from .gemm import fp32_gemm


#: Largest column count the one-threadgroup kernel can schedule.
MAX_DIM = 512

#: Smallest dimension the measured envelope accepts.
MIN_DIM = 64

#: Cyclic-Jacobi sweeps are cheap to cap; well-conditioned matrices converge
#: in roughly ten for the sizes below.
MAX_SWEEPS = 30

#: Relative off-diagonal tolerance for a rotation.  ``1e-7`` is close to FP32
#: resolution and stops the sweep once further rotations would only move
#: rounding noise.
TOL = 1e-7


#: Shapes (rows, columns) on which the kernel was measured to beat
#: ``torch.linalg.pinv``.  Filled from the benchmark in the test module; the
#: predicate is the contract the dispatcher relies on.
SUPPORTED_SHAPES = frozenset(
    {
        (64, 64),
        (128, 64),
        (96, 64),
        (64, 160),
        (64, 192),
        (64, 224),
    }
)

#: Hermitian shapes whose eigh-plus-GEMM path was measured to win.  The
#: existing Metal eigensolver is slower than the torch fallback at every size
#: it supports, so the measured set is empty and hermitian inputs use the SVD
#: path above.  The branch stays here so a faster eigensolver can be wired in
#: without changing the public contract.
SUPPORTED_HERMITIAN_DIMS = frozenset()


_SVD_SOURCE = r"""
    // One threadgroup owns one matrix.  Every column pair is handled by a
    // power-of-two group of adjacent lanes: each lane owns a strided row set,
    // and the three dot products are reduced with xor shuffles.  All pairs
    // advance together through a round-robin tournament, so one barrier per
    // round is enough.
    uint tid = thread_position_in_threadgroup.x;
    uint batch = threadgroup_position_in_grid.z;
    const device float* Ab = A + ulong(batch) * M * N;
    device float* Wb = W + ulong(batch) * M * N;
    device float* Vb = V + ulong(batch) * N * N;
    device float* Sb = S + ulong(batch) * N;
    // MLX stages the tiny cutoff vector in constant memory.
    const constant float* Pb = Params;

    uint pair = tid / TPP;
    uint sub = tid % TPP;

    // Column-major work buffers: a Jacobi rotation updates whole columns, so
    // contiguous columns turn the otherwise strided row-major access into
    // coalesced loads and stores.  The transpose back happens after the
    // sweeps, where it costs only O(MN) instead of O(MN * sweeps).
    for (uint k = tid; k < M * N; k += THREADS) {
        uint i = k / N;
        uint j = k % N;
        Wb[j * M + i] = Ab[k];
    }
    for (uint k = tid; k < N * N; k += THREADS) {
        uint i = k / N;
        uint j = k % N;
        Vb[j * N + i] = (i == j) ? 1.0f : 0.0f;
    }
    threadgroup int flags[NP];
    threadgroup int active[1];
    threadgroup float invs2[N];
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint sweep = 0; sweep < MAX_SWEEPS; ++sweep) {
        if (sub == 0u) flags[pair] = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint round = 0; round < N - 1u; ++round) {
            uint p;
            uint q;
            if (pair == 0u) {
                p = round;
                q = N - 1u;
            } else {
                p = (round + pair) % (N - 1u);
                q = (round + N - 1u - pair) % (N - 1u);
            }
            if (p > q) {
                uint tmp = p;
                p = q;
                q = tmp;
            }

            float alpha = 0.0f;
            float beta = 0.0f;
            float gamma = 0.0f;
            for (uint i = sub; i < M; i += TPP) {
                float ap = Wb[p * M + i];
                float aq = Wb[q * M + i];
                alpha += ap * ap;
                beta += aq * aq;
                gamma += ap * aq;
            }
            alpha += simd_shuffle_xor(alpha, 1u);
            beta += simd_shuffle_xor(beta, 1u);
            gamma += simd_shuffle_xor(gamma, 1u);
            if (TPP > 2u) {
                alpha += simd_shuffle_xor(alpha, 2u);
                beta += simd_shuffle_xor(beta, 2u);
                gamma += simd_shuffle_xor(gamma, 2u);
            }
            if (TPP > 4u) {
                alpha += simd_shuffle_xor(alpha, 4u);
                beta += simd_shuffle_xor(beta, 4u);
                gamma += simd_shuffle_xor(gamma, 4u);
            }
            if (TPP > 8u) {
                alpha += simd_shuffle_xor(alpha, 8u);
                beta += simd_shuffle_xor(beta, 8u);
                gamma += simd_shuffle_xor(gamma, 8u);
            }

            float c = 1.0f;
            float s = 0.0f;
            if (alpha > 0.0f && beta > 0.0f) {
                float limit = JACOBI_TOL * sqrt(alpha * beta);
                if (fabs(gamma) > limit) {
                    float zeta = (beta - alpha) / (2.0f * gamma);
                    float t = (zeta >= 0.0f ? 1.0f : -1.0f) /
                              (fabs(zeta) + sqrt(1.0f + zeta * zeta));
                    c = 1.0f / sqrt(1.0f + t * t);
                    s = t * c;
                    if (sub == 0u) flags[pair] = 1;
                }
            }

            if (s != 0.0f) {
                for (uint i = sub; i < M; i += TPP) {
                    float ap = Wb[p * M + i];
                    float aq = Wb[q * M + i];
                    Wb[p * M + i] = c * ap - s * aq;
                    Wb[q * M + i] = s * ap + c * aq;
                }
                for (uint i = sub; i < N; i += TPP) {
                    float vp = Vb[p * N + i];
                    float vq = Vb[q * N + i];
                    Vb[p * N + i] = c * vp - s * vq;
                    Vb[q * N + i] = s * vp + c * vq;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            int total = 0;
            for (uint j = 0; j < NP; ++j) total += flags[j];
            active[0] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active[0] == 0) break;
    }

    // Column norms are the singular values; columns are orthogonal to FP32
    // resolution after the sweeps.
    if (tid < N) {
        float sum = 0.0f;
        for (uint i = 0; i < M; ++i) {
            float value = Wb[tid * M + i];
            sum += value * value;
        }
        Sb[tid] = sqrt(sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // torch.linalg.pinv discards singular values at or below
    // max(atol, rtol * s_max).  Fold 1/s^2 into V so the final product is a
    // single exact-FP32 GEMM.
    if (tid == 0u) {
        float smax = 0.0f;
        for (uint j = 0; j < N; ++j) smax = fmax(smax, Sb[j]);
        float threshold = fmax(Pb[1], Pb[0] * smax);
        for (uint j = 0; j < N; ++j) {
            invs2[j] = (Sb[j] > threshold) ? 1.0f / (Sb[j] * Sb[j]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < N) {
        float scale = invs2[tid];
        for (uint i = 0; i < N; ++i) Vb[tid * N + i] *= scale;
    }
"""

_SVD_SOURCE = _SVD_SOURCE.replace("JACOBI_TOL", f"{TOL}f")


def _svd_kernel():
    return kernel("pinv_jacobi_svd_v1", ["A", "Params"], ["W", "V", "S"], _SVD_SOURCE)


def _default_rtol(rows: int, cols: int) -> float:
    return float(max(rows, cols) * torch.finfo(torch.float32).eps)


def _thread_layout(cols: int) -> tuple[int, int]:
    """Pick a power-of-two lane group per column pair, capped at 1024 threads."""

    pairs = cols // 2
    tpp = min(16, max(4, 1024 // pairs))
    # The xor reduction needs a power of two.
    tpp = 1 << (tpp.bit_length() - 1)
    return tpp, tpp * pairs


def _eigh_path(matrix: torch.Tensor, rtol, atol) -> torch.Tensor:
    from .eigh import eigh

    n = int(matrix.shape[-1])
    values, vectors = eigh(matrix, UPLO="L")
    rt = _default_rtol(n, n) if rtol is None else float(rtol)
    at = 0.0 if atol is None else float(atol)
    largest = values.abs().max()
    threshold = torch.maximum(
        torch.as_tensor(at, dtype=values.dtype, device=values.device),
        largest * rt,
    )
    keep = values.abs() > threshold
    reciprocal = torch.where(
        keep,
        1.0 / values,
        torch.zeros_like(values),
    )
    scaled = vectors * reciprocal.unsqueeze(0)
    result = fp32_gemm(to_mx(scaled), to_mx(vectors), transpose_b=True)
    return to_torch(result, like=matrix)


def pinv_supported(
    matrix: torch.Tensor,
    *,
    rtol=None,
    atol=None,
    hermitian: bool = False,
) -> bool:
    """Whether :func:`pinv` handles ``matrix`` on the Metal path.

    Cheap shape/dtype/device checks only: no compilation, allocation or GPU
    synchronisation.  Only measured-winning shapes return ``True``.
    """

    if not torch.is_tensor(matrix) or not metal_enabled():
        return False
    if matrix.dtype is not torch.float32 or not matrix.is_floating_point():
        return False
    if matrix.device.type != "mps" or matrix.dim() != 2:
        return False
    rows, cols = int(matrix.shape[0]), int(matrix.shape[1])
    if not (aligned(rows, 32) and aligned(cols, 32)):
        return False
    if min(rows, cols) < MIN_DIM or max(rows, cols) > MAX_DIM:
        return False
    if hermitian:
        if rows != cols:
            return False
    return (rows, cols) in SUPPORTED_SHAPES


def pinv(
    matrix: torch.Tensor,
    *,
    rtol=None,
    atol=None,
    hermitian: bool = False,
) -> torch.Tensor:
    """Return the Moore-Penrose pseudoinverse of an FP32 matrix.

    ``matrix`` must be a 2-D FP32 MPS tensor with both dimensions multiples of
    32 in the measured envelope.  ``rtol``/``atol`` follow
    :func:`torch.linalg.pinv`; defaults are ``max(m, n) * eps`` and ``0``.
    ``hermitian=True`` uses the symmetric eigensolver when available.  The
    input is never modified and the result keeps its dtype and device.
    """

    if not pinv_supported(matrix, rtol=rtol, atol=atol, hermitian=hermitian):
        raise ValueError(
            "Metal pinv needs a 2-D FP32 MPS matrix whose dimensions are "
            f"multiples of 32 in [{MIN_DIM}, {MAX_DIM}] and whose shape was "
            "measured to beat torch"
        )

    if hermitian and int(matrix.shape[-1]) in SUPPORTED_HERMITIAN_DIMS:
        return _eigh_path(matrix, rtol, atol)

    rows, cols = int(matrix.shape[0]), int(matrix.shape[1])
    transposed = rows < cols
    work = matrix.T if transposed else matrix
    m, n = int(work.shape[0]), int(work.shape[1])

    rt = _default_rtol(rows, cols) if rtol is None else float(rtol)
    at = 0.0 if atol is None else float(atol)
    params = mx.array([rt, at], dtype=mx.float32)
    tpp, threads = _thread_layout(n)
    wc, vc, _ = _svd_kernel()(
        inputs=[to_mx(work), params],
        template=[
            ("M", m),
            ("N", n),
            ("NP", n // 2),
            ("TPP", tpp),
            ("THREADS", threads),
            ("MAX_SWEEPS", MAX_SWEEPS),
        ],
        grid=(threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(n, m), (n, n), (n,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32],
    )
    # MLX must retire the SVD command buffer before the GEMM reads its
    # outputs; chaining two custom kernels lazily can stall the command queue.
    w = mx.contiguous(mx.transpose(wc))
    v = mx.contiguous(mx.transpose(vc))
    mx.eval(w, v)
    inverse = fp32_gemm(v, w, transpose_b=True)
    result = to_torch(inverse, like=matrix)
    return result.T if transposed else result


__all__ = [
    "MAX_DIM",
    "MAX_SWEEPS",
    "MIN_DIM",
    "SUPPORTED_HERMITIAN_DIMS",
    "SUPPORTED_SHAPES",
    "pinv",
    "pinv_supported",
]
