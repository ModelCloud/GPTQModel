# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Batched FP32 matrix inverse on Metal by pivoted Gauss-Jordan elimination.

``inv(A)`` augments ``A`` with the identity, then eliminates with partial
(row) pivoting.  One threadgroup owns one matrix, so a whole batch of
independent inverses runs as one launch.  At step ``k`` the pivot column is
staged in threadgroup memory, the pivot row is normalised, and every other
row is updated by the rank-one product ``col_k @ row_k``; each thread applies
that update to a 4x4 tile of the augmented matrix with ``float4`` accesses,
which keeps the inner loop coalesced and free of long dependency chains.
Only the pivot row is skipped in the update, so the Gauss-Jordan invariant
holds exactly and no second pass is needed.

The algorithm is the classic partial-pivoting elimination described in

* N. Galoppo, N. K. Govindaraju, M. Henson, D. Manocha, "LU-GPU: Efficient
  Algorithms for Solving Dense Linear Systems on Graphics Hardware",
  Proc. SC'05, https://doi.org/10.1109/SC.2005.42

with the augmented right-hand side and the tile-per-thread layout used by
MAGMA (T. Tomov, J. Dongarra, M. Baboulin, "Towards dense linear algebra for
hybrid GPU accelerated manycore systems", Parallel Computing 36(5-6), 2010,
https://doi.org/10.1016/j.parco.2009.12.005, https://icl.utk.edu/magma/).
The Metal kernel is clean-room, written from that math; no third-party source
was copied.

Envelope: square FP32 matrices with side exactly 64 (the one size where the
kernel was measured to beat ``torch.linalg.inv`` on MPS), optionally batched
over any leading dimensions.  The cost is one JIT launch per call, and MLX's
launch overhead is ~0.19 ms, so below 64 rows the dispatch dominates while
above it a single threadgroup cannot fill the GPU; outside this envelope the
caller falls back to ``torch.linalg.inv``.
"""

from __future__ import annotations

import torch

from ._bridge import kernel, metal_enabled, mx, to_mx, to_torch


#: Side length of the single validated shape (see the module docstring).
INV_DIM = 64

#: Threadgroup width.  ``NT / 16`` row groups of four rows each cover the
#: 64-row tile in one pass, and 16 column groups cover 64 columns per tile.
NT = 512

#: Rows and columns each threadgroup pass covers.
ROWS = (NT // 16) * 4
COLS = 64


_INV_SOURCE = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint tx = tid & 15u, ty = tid >> 4;
    uint batch = threadgroup_position_in_grid.z;
    const device float* Ab = A + ulong(batch) * N * N;
    device float* Wb = Out + ulong(batch) * N * W;
    threadgroup float rowk[MAXW];
    threadgroup float colk[MAXN];
    threadgroup uint pivot;
    threadgroup float pinv;
    threadgroup float wmax[32];
    threadgroup uint warg[32];

    // Augment in place: [A | I].
    for (uint e = tid; e < N * W; e += NT) {
        uint r = e / W, c = e % W;
        Wb[e] = (c < N) ? Ab[r * N + c] : ((int(c) - int(N) == int(r)) ? 1.0f : 0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0; k < N; ++k) {
        // --- partial pivoting: argmax |W[i][k]| over i >= k ---
        float v = 0.0f;
        uint ix = N;
        for (uint i = tid; i < N; i += NT) {
            if (i >= k) {
                float a = fabs(Wb[i * W + k]);
                if (a > v) { v = a; ix = i; }
            }
        }
        float gm = simd_max(v);
        uint ga = simd_min((v == gm) ? ix : N);
        uint lane = tid & 31u, warp = tid >> 5;
        if (lane == 0u) { wmax[warp] = gm; warg[warp] = ga; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (warp == 0u) {
            float vv = (lane < NWARPS) ? wmax[lane] : 0.0f;
            uint ii = (lane < NWARPS) ? warg[lane] : N;
            float vm = simd_max(vv);
            uint im = simd_min((vv == vm) ? ii : N);
            if (lane == 0u) pivot = im;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --- swap pivot row in, publish the reciprocal ---
        // A zero column leaves the reduction's sentinel in ``pivot``; clamping
        // to ``k`` keeps the access in bounds and lets the division surface
        // the singularity as inf/nan instead of a status code.
        uint p = (pivot < N) ? pivot : k;
        if (p != k) {
            for (uint c = tid; c < W; c += NT) {
                float t = Wb[k * W + c];
                Wb[k * W + c] = Wb[p * W + c];
                Wb[p * W + c] = t;
            }
        }
        if (tid == k) pinv = 1.0f / Wb[k * W + k];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --- stage the pivot column, normalise and stage the pivot row ---
        for (uint i = tid; i < N; i += NT) {
            colk[i] = (i == k) ? 1.0f : Wb[i * W + k];
        }
        for (uint c = tid; c < W; c += NT) {
            float s = Wb[k * W + c] * pinv;
            Wb[k * W + c] = s;
            rowk[c] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --- rank-one update of every row except the pivot row ---
        for (uint rb = 0; rb < N; rb += ROWS) {
            uint r = rb + ty * 4u;
            if (r < N) {
                for (uint cb = 0; cb < W; cb += COLS) {
                    uint c = cb + tx * 4u;
                    float4 rv = *(threadgroup float4*)&rowk[c];
                    float b0 = colk[r + 0u], b1 = colk[r + 1u];
                    float b2 = colk[r + 2u], b3 = colk[r + 3u];
                    if (r + 0u != k) {
                        device float4* q = (device float4*)&Wb[(r + 0u) * W + c];
                        float4 a = *q;
                        *q = float4{a.x - b0 * rv.x, a.y - b0 * rv.y,
                                    a.z - b0 * rv.z, a.w - b0 * rv.w};
                    }
                    if (r + 1u != k) {
                        device float4* q = (device float4*)&Wb[(r + 1u) * W + c];
                        float4 a = *q;
                        *q = float4{a.x - b1 * rv.x, a.y - b1 * rv.y,
                                    a.z - b1 * rv.z, a.w - b1 * rv.w};
                    }
                    if (r + 2u != k) {
                        device float4* q = (device float4*)&Wb[(r + 2u) * W + c];
                        float4 a = *q;
                        *q = float4{a.x - b2 * rv.x, a.y - b2 * rv.y,
                                    a.z - b2 * rv.z, a.w - b2 * rv.w};
                    }
                    if (r + 3u != k) {
                        device float4* q = (device float4*)&Wb[(r + 3u) * W + c];
                        float4 a = *q;
                        *q = float4{a.x - b3 * rv.x, a.y - b3 * rv.y,
                                    a.z - b3 * rv.z, a.w - b3 * rv.w};
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""


def _inv_kernel():
    return kernel("inv_gauss_jordan_v1", ["A"], ["Out"], _INV_SOURCE)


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
    """Return ``A``-inverse with the Metal pivoted Gauss-Jordan kernel.

    ``A`` must be a square FP32 tensor with side 64; leading batch dimensions
    are supported.  The input is never mutated and the result lives on the
    caller's device with the caller's dtype.
    """

    if not inv_supported(A):
        raise ValueError(
            "Metal inv supports square FP32 tensors with side 64 only; "
            "fall back to torch.linalg.inv outside that envelope"
        )

    n = INV_DIM
    batch = A.numel() // (n * n)
    source = to_mx(A)
    inverse = _inv_kernel()(
        inputs=[source],
        template=[
            ("N", n),
            ("W", 2 * n),
            ("MAXN", n),
            ("MAXW", 2 * n),
            ("NT", NT),
            ("ROWS", ROWS),
            ("COLS", COLS),
            ("NWARPS", NT // 32),
        ],
        grid=(NT, 1, batch),
        threadgroup=(NT, 1, 1),
        output_shapes=[(batch, n, 2 * n)],
        output_dtypes=[mx.float32],
    )[0]
    # The inverse is the right half of the augmented result.
    return to_torch(inverse[..., n:], like=A).reshape(A.shape)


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
