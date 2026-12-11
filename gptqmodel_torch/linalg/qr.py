# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""QR factorization of tall-skinny FP32 matrices on Metal.

Two algorithms live here.  The public :func:`qr` uses the GEMM-dominated
Cholesky-QR factorization, because on Apple GPUs it is the only one of the two
that beats ``torch.linalg.qr`` for the tall-skinny shapes this module accepts:

    A = Q R,   G = A^T A = L L^T,   R = L^T,   Q = A R^-1.

Every large operation is an exact-FP32 :func:`gemm.fp32_gemm`; the small
``n x n`` Cholesky factor and the triangular inverse use JIT Metal kernels.
This is the "Gram matrix" / Cholesky-QR family analysed for GPU
tall-skinny problems by Thies and Roehrig-Zoellner, "Implementation of QR
factorization of tall and very skinny matrices on current GPUs",
arXiv:2603.20889 (2026), and by Guan and Fan, "An improved error analysis of
CholeskyQR with the randomized model", arXiv:2410.09389 (2024).

:func:`qr_householder` is the blocked Householder reference implementation
requested for this op: a panel of Householder reflectors is built with a
threadgroup-resident kernel, compacted into the WY form, and the trailing
columns are updated with :func:`gemm.fp32_gemm`.  The panel recurrence is the
classic one described by Demmel, Grigori, Hoemmen and Langou,
"Communication-optimal parallel and sequential QR and LU factorizations:
theory and practice", arXiv:0806.2159 (2008), whose TSQR construction is the
row-blocked version of the same Householder reduction.  On this GPU the
sequential panel updates are latency-bound and measured slower than torch for
every shape tried, so the public :func:`qr` does not take that path; it is kept
as a clean-room, parity-tested alternative.

The supported envelope is deliberately narrow: 2-D FP32 MPS matrices with
``m >= n``, ``n`` a multiple of 32 in ``[64, 256]``, and ``m`` large enough
that the measured Cholesky-QR path wins (``m >= 2048``, or ``m >= 4096`` when
``n == 256``).  Batched operands and ``mode="complete"`` are not claimed.
Outside the envelope :func:`qr_supported` returns ``False`` and :func:`qr`
raises ``ValueError``; callers fall back to torch.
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
from .tri_inv import inverse_lower


#: Smallest and largest supported column count.  The lower bound is the
#: smallest width for which the panel/GEMM tiles are worthwhile; the upper
#: bound is where the serial ``n x n`` Cholesky kernel still beats torch.
MIN_COLUMNS = 64
MAX_COLUMNS = 256

#: Measured lower bound on the row count.  Cholesky-QR becomes competitive
#: once the two ``m x n x n`` GEMMs dominate the small factorizations.
MIN_ROWS = 2048
MIN_ROWS_256 = 4096

#: Panel width of the blocked Householder reference path.  It is also the GEMM
#: tile width, so it must be a multiple of 32 (and of the 16-deep GEMM K tile).
PANEL = 32

#: Warps in the Householder panel kernel (256 threads per threadgroup).
PANEL_WARPS = 8


_CHOLESKY_SOURCE = r"""
    // Unblocked Cholesky of one N x N Gram matrix.  The diagonal is produced
    // by thread 0, then the strict lower column is updated by every thread in
    // parallel.  L is zeroed first so its upper triangle is a true zero block;
    // the caller transposes it into the upper-triangular R.
    uint tid = thread_position_in_threadgroup.x;
    uint T = THREADS;
    for (uint idx = tid; idx < N * N; idx += T) L[idx] = 0.0f;
    threadgroup_barrier(mem_flags::mem_device);
    for (uint j = 0; j < N; ++j) {
        if (tid == 0) {
            float acc = G[j * N + j];
            for (uint k = 0; k < j; ++k) {
                float v = L[j * N + k];
                acc -= v * v;
            }
            // Clamping keeps a numerically indefinite Gram matrix finite; the
            // envelope only claims well-conditioned full-rank inputs.
            L[j * N + j] = sqrt(max(acc, 0.0f));
        }
        threadgroup_barrier(mem_flags::mem_device);
        for (uint i = j + 1u + tid; i < N; i += T) {
            float acc = G[i * N + j];
            for (uint k = 0; k < j; ++k) acc -= L[i * N + k] * L[j * N + k];
            L[i * N + j] = acc / L[j * N + j];
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
"""


_PANEL_SOURCE = r"""
    // Blocked Householder panel: B reflectors are built in place on the
    // column-major panel P (B x M), compacted into the WY factor T, and
    // returned as VT = V^T, U = V T^T and Y = V T.  The caller applies U to
    // the trailing columns and Y when accumulating Q, both with exact-FP32
    // GEMMs.  Reflector j is computed by warp j % W and applied by every warp
    // to its share of the remaining panel columns.
    uint tid = thread_position_in_threadgroup.x;
    uint lane = tid & 31u;
    uint warp = tid >> 5u;
    threadgroup float S[B][BP];
    threadgroup float Tm[B][BP];
    threadgroup float Tau[B];
    threadgroup float Alpha[B];

    // The kernel needs a writable panel; P itself is a read-only input.
    for (uint i = tid; i < M * B; i += THREADS) Pw[i] = P[i];
    BARRIER;
    for (uint j = 0; j < B; ++j) {
        if (warp == (j % W)) {
            float ss = 0.0f;
            for (uint r = j + lane; r < M; r += 32u) {
                float x = Pw[j * M + r];
                ss += x * x;
            }
            for (uint off = 16u; off > 0u; off >>= 1) ss += simd_shuffle_xor(ss, off);
            float norm = sqrt(ss);
            float x0 = Pw[j * M + j];
            float alpha = (norm > 0.0f) ? -copysign(norm, x0) : 0.0f;
            float denom = x0 - alpha;
            float scale = (norm > 0.0f) ? (1.0f / denom) : 0.0f;
            float vv = (lane == 0u) ? 1.0f : 0.0f;
            for (uint r = lane; r < j; r += 32u) VT[j * M + r] = 0.0f;
            for (uint r = j + lane; r < M; r += 32u) {
                float v = (r == j) ? 1.0f : Pw[j * M + r] * scale;
                VT[j * M + r] = v;
                if (r > j) vv += v * v;
            }
            for (uint off = 16u; off > 0u; off >>= 1) vv += simd_shuffle_xor(vv, off);
            float tau = (norm > 0.0f) ? (2.0f / vv) : 0.0f;
            if (lane == 0) { Tau[j] = tau; Alpha[j] = alpha; }
        }
        BARRIER;
        float tau = Tau[j];
        for (uint l = warp; l < j; l += W) {
            float dot = 0.0f;
            for (uint r = j + lane; r < M; r += 32u) {
                dot += VT[l * M + r] * VT[j * M + r];
            }
            for (uint off = 16u; off > 0u; off >>= 1) dot += simd_shuffle_xor(dot, off);
            if (lane == 0) S[l][j] = dot;
        }
        for (uint c = j + 1u + warp; c < B; c += W) {
            float dot = 0.0f;
            for (uint r = j + lane; r < M; r += 32u) {
                dot += VT[j * M + r] * Pw[c * M + r];
            }
            for (uint off = 16u; off > 0u; off >>= 1) dot += simd_shuffle_xor(dot, off);
            float factor = tau * dot;
            for (uint r = j + lane; r < M; r += 32u) {
                Pw[c * M + r] -= factor * VT[j * M + r];
            }
        }
        BARRIER;
    }
    // T[j,j] = tau_j and T[i,j] = -tau_j * sum_l T[i,l] (v_l^T v_j).
    if (tid == 0) {
        for (uint j = 0; j < B; ++j) {
            Tm[j][j] = Tau[j];
            for (int i = (int)j - 1; i >= 0; --i) {
                float acc = 0.0f;
                for (uint l = (uint)i; l < j; ++l) acc += Tm[i][l] * S[l][j];
                Tm[i][j] = -Tau[j] * acc;
            }
        }
    }
    BARRIER;
    // U = V T^T, Y = V T, and the upper-triangular panel factor R.
    for (uint r = tid; r < M; r += THREADS) {
        for (uint i = 0; i < B; ++i) {
            float u = 0.0f;
            float y = 0.0f;
            for (uint l = 0; l < B; ++l) {
                float v = (r >= l) ? VT[l * M + r] : 0.0f;
                if (l >= i) u += v * Tm[i][l];
                if (l <= i) y += v * Tm[l][i];
            }
            U[r * B + i] = u;
            Y[r * B + i] = y;
        }
    }
    for (uint idx = tid; idx < B * B; idx += THREADS) {
        uint r = idx / B;
        uint c = idx % B;
        float val = 0.0f;
        if (r < c) val = Pw[c * M + r];
        else if (r == c) val = Alpha[r];
        Rp[idx] = val;
    }
"""


def _chol_kernel():
    return kernel("qr_cholesky_v1", ["G"], ["L"], _CHOLESKY_SOURCE)


def _panel_kernel():
    # Device-memory ordering is required because VT/Pw are exchanged between
    # warps through global memory between reflectors.
    source = _PANEL_SOURCE.replace(
        "BARRIER;", "threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);"
    )
    return kernel("qr_householder_panel_v1", ["P"], ["VT", "U", "Y", "Rp", "Pw"], source)


def _cholesky_factor(gram):
    """Return the lower Cholesky factor of an ``n x n`` Gram matrix."""

    n = int(gram.shape[0])
    threads = min(n, 256)
    return _chol_kernel()(
        inputs=[gram],
        template=[("N", n), ("THREADS", threads)],
        grid=(threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(n, n)],
        output_dtypes=[mx.float32],
    )[0]


def _pad_rows(matrix):
    """Return ``(source_view, padded_matrix, padded_rows)``.

    ``source_view`` is the DLPack view of the MPS input.  The caller must keep
    it in scope until the result has been evaluated, even when the padded
    matrix is a fresh concatenation that references it lazily.
    """

    m, n = int(matrix.shape[0]), int(matrix.shape[1])
    padded = (m + 31) // 32 * 32
    source = to_mx(matrix)
    a = source
    if padded != m:
        a = mx.concatenate([source, mx.zeros((padded - m, n), dtype=mx.float32)], axis=0)
    return source, a, padded


def _cholesky_qr(matrix):
    """Cholesky-QR: ``A^T A = L L^T``, ``R = L^T``, ``Q = A R^-1``."""

    m = int(matrix.shape[0])
    source, a, _ = _pad_rows(matrix)
    # Keep ``source`` alive until ``to_torch`` has evaluated Q; the MLX view
    # wraps the MPS buffer through DLPack and is not safe to release early.
    gram = fp32_gemm(mx.contiguous(a.T), a)
    lower = _cholesky_factor(gram)
    r = mx.contiguous(lower.T)
    # inverse_lower needs a lower factor: (R^T)^-1 = R^-T, so
    # A @ ((R^T)^-1)^T = A R^-1 = Q.
    inv_rt = inverse_lower(mx.contiguous(r.T))
    q = fp32_gemm(a, inv_rt, transpose_b=True)[:m, :]
    return to_torch(q, like=matrix), to_torch(r, like=matrix)


def _householder_panel(panel):
    """Factor one ``PANEL``-wide column-major panel."""

    rows = int(panel.shape[1])
    return _panel_kernel()(
        inputs=[panel],
        template=[
            ("M", rows),
            ("B", PANEL),
            ("BP", PANEL + 1),
            ("W", PANEL_WARPS),
            ("THREADS", PANEL_WARPS * 32),
        ],
        grid=(PANEL_WARPS * 32, 1, 1),
        threadgroup=(PANEL_WARPS * 32, 1, 1),
        output_shapes=[
            (PANEL, rows),
            (rows, PANEL),
            (rows, PANEL),
            (PANEL, PANEL),
            (PANEL, rows),
        ],
        output_dtypes=[mx.float32] * 5,
    )


def qr_householder(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Blocked Householder QR (reference path; slower than torch on this GPU).

    The panel of :data:`PANEL` reflectors is built by one Metal kernel, then
    the compact WY form updates the trailing columns with two exact-FP32 GEMMs
    per panel.  Q is accumulated by replaying the panels in reverse.  This is
    a clean-room implementation of the recurrence in arXiv:0806.2159 and is
    kept for parity testing; :func:`qr` uses the faster Cholesky-QR path.
    """

    if not _householder_supported(matrix):
        raise ValueError(
            "Metal qr_householder needs a 2-D FP32 MPS matrix with m >= n, "
            "n a multiple of 32 and n >= 32"
        )
    m, n = int(matrix.shape[0]), int(matrix.shape[1])
    source, a, padded = _pad_rows(matrix)
    panels = n // PANEL

    panel = mx.contiguous(a[:, :PANEL].T)
    trailing = mx.contiguous(a[:, PANEL:]) if n > PANEL else None
    vts: list = []
    ys: list = []
    rows: list = []
    for p in range(panels):
        k = p * PANEL
        vt, u, y, rp, _ = _householder_panel(panel)
        if p == panels - 1:
            row = mx.concatenate([mx.zeros((PANEL, k), dtype=mx.float32), rp], axis=1) if k else rp
        else:
            w = fp32_gemm(vt, trailing)
            g = fp32_gemm(u, w)
            upper = trailing[:PANEL, :] - g[:PANEL, :]
            parts = []
            if k:
                parts.append(mx.zeros((PANEL, k), dtype=mx.float32))
            parts += [rp, upper]
            row = mx.concatenate(parts, axis=1)
            panel = mx.contiguous(trailing[PANEL:, :PANEL].T - g[PANEL:, :PANEL].T)
            trailing = trailing[PANEL:, PANEL:] - g[PANEL:, PANEL:]
        rows.append(row)
        vts.append(vt)
        ys.append(y)
    r = mx.concatenate(rows, axis=0)

    q = mx.eye(padded, n, dtype=mx.float32)
    for p in range(panels - 1, -1, -1):
        k = p * PANEL
        wq = fp32_gemm(vts[p], q[k:padded, :])
        delta = fp32_gemm(ys[p], wq)
        q = mx.concatenate([q[:k, :], q[k:padded, :] - delta], axis=0)
    return to_torch(q[:m, :], like=matrix), to_torch(r, like=matrix)


def _householder_supported(matrix: torch.Tensor) -> bool:
    if not metal_enabled() or not torch.is_tensor(matrix):
        return False
    if matrix.device.type != "mps" or matrix.dtype is not torch.float32:
        return False
    if not matrix_ok(matrix, dims=2):
        return False
    m, n = int(matrix.shape[0]), int(matrix.shape[1])
    return m >= n and n >= 32 and aligned(n, 32)


def qr_supported(matrix: torch.Tensor, *, mode: str = "reduced") -> bool:
    """Whether :func:`qr` handles ``matrix`` on the measured winning envelope."""

    if mode != "reduced":
        return False
    if not metal_enabled() or not torch.is_tensor(matrix):
        return False
    if matrix.device.type != "mps" or not same_float_dtype(matrix):
        return False
    if matrix.dtype is not torch.float32:
        return False
    if not matrix_ok(matrix, dims=2):
        return False
    m, n = int(matrix.shape[0]), int(matrix.shape[1])
    if m < n or not aligned(n, 32):
        return False
    if n < MIN_COLUMNS or n > MAX_COLUMNS:
        return False
    return m >= (MIN_ROWS_256 if n == 256 else MIN_ROWS)


def qr(matrix: torch.Tensor, *, mode: str = "reduced") -> tuple[torch.Tensor, torch.Tensor]:
    """Return the reduced QR factorization ``(Q, R)`` of ``matrix`` on Metal.

    ``Q`` is ``m x n`` with orthonormal columns and ``R`` is ``n x n`` upper
    triangular with a positive diagonal.  Only ``mode="reduced"`` is claimed;
    outside :func:`qr_supported` the call raises ``ValueError`` so the caller
    can fall back to ``torch.linalg.qr``.
    """

    if not qr_supported(matrix, mode=mode):
        raise ValueError(
            "Metal qr needs a 2-D FP32 MPS matrix with m >= n, n a multiple of 32 "
            f"in [{MIN_COLUMNS}, {MAX_COLUMNS}], and m large enough "
            f"(m >= {MIN_ROWS}, or m >= {MIN_ROWS_256} for n == 256); "
            'only mode="reduced" is supported'
        )
    return _cholesky_qr(matrix)


__all__ = ["qr", "qr_householder", "qr_supported"]
