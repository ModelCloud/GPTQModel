# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""General ``torch.linalg.solve`` on Metal via pivoted LU.

``A X = B`` is solved by factoring ``P A = L U`` with partial pivoting and
running forward/back substitution against ``P B``.  Two schedules are used:

* one fused launch per batch slice for small systems (the factor and, for
  ``n == 64``, the right-hand side live in threadgroup memory), and
* a blocked right-looking factorization for larger systems: a 32-column
  panel kernel (pivot search, row interchange, rank-1 updates), a triangular
  solve that completes the panel's ``U12`` block, and a trailing
  ``A22 -= L21 U12`` update through the exact-FP32 batched GEMM in
  :mod:`gptqmodel_torch.linalg.gemm`.

The blocked panel factorization with partial pivoting is the standard GPU
schedule described by the MAGMA project (University of Tennessee,
``magma_dgetrf``), https://github.com/icl-utk-edu/magma.  Clean-room: the
Metal kernels below were written from that description, not copied from
MAGMA (BSD-3-Clause) or any GPL/AGPL implementation.

Performance status (M-series, torch 2.17, MLX): the fused kernel is slower
than ``torch.linalg.solve`` outside the 64x64 envelope below, and the blocked
path is slower still.  For ``n == 64`` with at most eight right-hand sides and
a batch of at most sixteen, :func:`solve` delegates to the faster fused
``solve_ex`` kernel, which now clears the torch performance gate.  Everything
else stays on torch.  :func:`_solve_metal` remains available to tests and for
the larger shapes the dispatcher does not select.
"""

from __future__ import annotations

from math import prod

import torch

from ._bridge import (
    aligned,
    kernel,
    metal_enabled,
    mx,
    same_device,
    to_mx_many,
    to_torch,
)
from .gemm import _batched_gemm, _index
from .solve_ex import solve_ex, solve_ex_supported


#: Width of the panel factored by the pivoted-LU kernel, in columns/rows.
BLOCK = 32

#: Smallest system the kernels are written for.
MIN_DIM = 64

#: Largest system handled by the single-launch fused kernel.
FUSED_MAX = 128

#: Threads per batch slice.
THREADS = 256


_FUSED_SOURCE = r"""
    // Whole solve in one launch for a small matrix: stage A and B, factor
    // P A = L U with partial pivoting (interchanging B's rows in the same
    // step), then forward/back substitute.  One threadgroup owns one batch
    // slice and the device buffers double as the working copy.
    //
    // The pivot search and the row interchange run in lane 0: a scan of N
    // entries is cheaper than a barrier reduction at these sizes, so a
    // column costs only two barriers.  Each right-hand-side column is
    // independent, so the substitutions run inside one thread.
    uint batch = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    const device float* Ab = A + ulong(batch) * ulong(N) * ulong(N);
    const device float* Bb = B + ulong(batch) * ulong(N) * ulong(K);
    device float* Fb = F + ulong(batch) * ulong(N) * ulong(N);
    device float* Xb = X + ulong(batch) * ulong(N) * ulong(K);

    for (uint index = tid; index < N * N; index += T) {
        Fb[index] = Ab[index];
    }
    for (uint index = tid; index < N * K; index += T) {
        Xb[index] = Bb[index];
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint j = 0u; j < N; ++j) {
        if (tid == 0u) {
            float best = 0.0f;
            uint best_row = j;
            for (uint row = j; row < N; ++row) {
                float value = fabs(Fb[row * N + j]);
                if (value > best) {
                    best = value;
                    best_row = row;
                }
            }
            if (best_row != j) {
                for (uint col = 0u; col < N; ++col) {
                    float swap = Fb[j * N + col];
                    Fb[j * N + col] = Fb[best_row * N + col];
                    Fb[best_row * N + col] = swap;
                }
                for (uint col = 0u; col < K; ++col) {
                    float swap = Xb[j * K + col];
                    Xb[j * K + col] = Xb[best_row * K + col];
                    Xb[best_row * K + col] = swap;
                }
            }
            float diag = Fb[j * N + j];
            for (uint row = j + 1u; row < N; ++row) {
                Fb[row * N + j] /= diag;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        // Column-parallel rank-1 update: a warp's lanes touch consecutive
        // columns, so the wide stores coalesce.
        for (uint col = j + 1u + tid; col < N; col += T) {
            float top = Fb[j * N + col];
            for (uint row = j + 1u; row < N; ++row) {
                Fb[row * N + col] -= Fb[row * N + j] * top;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }

    for (uint col = tid; col < K; col += T) {
        for (uint i = 0u; i < N; ++i) {
            float acc = Xb[i * K + col];
            for (uint j = 0u; j < i; ++j) {
                acc -= Fb[i * N + j] * Xb[j * K + col];
            }
            Xb[i * K + col] = acc;
        }
        for (int i = int(N) - 1; i >= 0; --i) {
            float acc = Xb[i * K + col];
            for (uint j = uint(i) + 1u; j < N; ++j) {
                acc -= Fb[i * N + j] * Xb[j * K + col];
            }
            Xb[i * K + col] = acc / Fb[i * N + i];
        }
    }
"""


_PANEL_SOURCE = r"""
    // Right-looking LU panel: for each column j in [K0, K0+W), choose the
    // largest-magnitude pivot below j, interchange the *whole* rows (so the
    // trailing block stays consistent without a separate laswp), then scale
    // the column and apply its rank-1 update to the rest of the panel.
    uint batch = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    const device float* Ab = A + ulong(batch) * ulong(N) * ulong(N);
    const device uint* Pivb = Piv + ulong(batch) * ulong(N);
    device float* Ob = Out + ulong(batch) * ulong(N) * ulong(N);
    device uint* POb = PivOut + ulong(batch) * uint(N);

    threadgroup float rv[256];
    threadgroup uint ri[256];

    for (uint index = tid; index < N * N; index += 256u) {
        Ob[index] = Ab[index];
    }
    for (uint index = tid; index < N; index += 256u) {
        POb[index] = Pivb[index];
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    for (uint j = K0; j < K0 + W; ++j) {
        float best = 0.0f;
        uint best_row = j;
        for (uint row = j + tid; row < N; row += 256u) {
            float value = fabs(Ob[row * N + j]);
            if (value > best) {
                best = value;
                best_row = row;
            }
        }
        rv[tid] = best;
        ri[tid] = best_row;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        for (uint stride = 128u; stride > 0u; stride >>= 1u) {
            if (tid < stride) {
                if (rv[tid + stride] > rv[tid]) {
                    rv[tid] = rv[tid + stride];
                    ri[tid] = ri[tid + stride];
                }
            }
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        }
        uint pivot = ri[0];
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (pivot != j) {
            for (uint col = tid; col < N; col += 256u) {
                float swap = Ob[j * N + col];
                Ob[j * N + col] = Ob[pivot * N + col];
                Ob[pivot * N + col] = swap;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        float diag = Ob[j * N + j];
        for (uint row = j + 1u + tid; row < N; row += 256u) {
            float multiplier = Ob[row * N + j] / diag;
            Ob[row * N + j] = multiplier;
            for (uint col = j + 1u; col < K0 + W; ++col) {
                Ob[row * N + col] -= multiplier * Ob[j * N + col];
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (tid == 0u) {
            POb[j] = pivot;
        }
    }
"""


_COMPOSE_SOURCE = r"""
    // Turn the recorded pivot sequence into a row permutation: starting from
    // the identity, replay each interchange.  ``perm[r]`` is then the original
    // row that ended up in position r, so (P A)[r, :] = A[perm[r], :].
    uint batch = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    threadgroup uint perm[N];
    const device uint* Pivb = Piv + ulong(batch) * uint(N);
    device uint* Outb = Out + ulong(batch) * uint(N);
    if (tid == 0u) {
        for (uint row = 0u; row < N; ++row) {
            perm[row] = row;
        }
        for (uint j = 0u; j < N; ++j) {
            uint pivot = Pivb[j];
            uint swap = perm[j];
            perm[j] = perm[pivot];
            perm[pivot] = swap;
        }
        for (uint row = 0u; row < N; ++row) {
            Outb[row] = perm[row];
        }
    }
"""


_TRSM_SOURCE = r"""
    // Complete the panel's upper block: solve L11 @ U12 = A12 in place,
    // where L11 is the unit lower-triangular panel and A12 is the
    // ``W x M`` block to its right.  Only columns [C0, C0 + M) change.
    uint batch = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    const device float* Ab = A + ulong(batch) * uint(N) * uint(N);
    device float* Ob = Out + ulong(batch) * uint(N) * uint(N);
    for (uint index = tid; index < N * N; index += 256u) {
        Ob[index] = Ab[index];
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint i = 0u; i < W; ++i) {
        for (uint col = tid; col < M; col += 256u) {
            float acc = Ob[(K0 + i) * N + C0 + col];
            for (uint j = 0u; j < i; ++j) {
                acc -= Ob[(K0 + i) * N + K0 + j] * Ob[(K0 + j) * N + C0 + col];
            }
            Ob[(K0 + i) * N + C0 + col] = acc;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
"""


_TRAILING_SUB_SOURCE = r"""
    // Out = A, with the trailing block replaced by A22 - L21 @ U12.
    uint batch = threadgroup_position_in_grid.y;
    uint index = threadgroup_position_in_grid.x * 256u + thread_position_in_threadgroup.x;
    if (index >= N * N) return;
    uint row = index / N;
    uint col = index % N;
    const device float* Ab = A + ulong(batch) * uint(N) * uint(N);
    const device float* Cb = C + ulong(batch) * uint(M) * uint(M);
    device float* Outb = Out + ulong(batch) * uint(N) * uint(N);
    float value = Ab[index];
    if (row >= R0 && col >= C0) {
        value -= Cb[(row - R0) * M + (col - C0)];
    }
    Outb[index] = value;
"""


_FORWARD_SOURCE = r"""
    // Solve L Y = P B.  L is unit lower triangular; its multipliers live
    // below the diagonal of the factor.  One threadgroup owns a batch slice,
    // lanes stride over the K right-hand sides, and the i loop is sequential
    // because row i depends on every earlier row.
    uint batch = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    const device float* Ab = A + ulong(batch) * N * N;
    const device float* Bb = B + ulong(batch) * N * K;
    const device uint* Pb = Perm + ulong(batch) * N;
    device float* Yb = Y + ulong(batch) * N * K;
    for (uint i = 0u; i < N; ++i) {
        uint source = Pb[i];
        for (uint col = tid; col < K; col += 256u) {
            float acc = Bb[source * K + col];
            for (uint j = 0u; j < i; ++j) {
                acc -= Ab[i * N + j] * Yb[j * K + col];
            }
            Yb[i * K + col] = acc;
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
"""


_BACK_SOURCE = r"""
    // Solve U X = Y in reverse row order.
    uint batch = threadgroup_position_in_grid.x;
    uint tid = thread_position_in_threadgroup.x;
    const device float* Ab = A + ulong(batch) * N * N;
    const device float* Yb = Y + ulong(batch) * N * K;
    device float* Xb = X + ulong(batch) * N * K;
    for (int i = int(N) - 1; i >= 0; --i) {
        for (uint col = tid; col < K; col += 256u) {
            float acc = Yb[i * K + col];
            for (uint j = uint(i) + 1u; j < N; ++j) {
                acc -= Ab[i * N + j] * Xb[j * K + col];
            }
            Xb[i * K + col] = acc / Ab[i * N + i];
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
"""


def _fused_kernel():
    return kernel("solve_fused_v1", ["A", "B"], ["F", "X"], _FUSED_SOURCE)


def _panel_kernel():
    return kernel("solve_lu_panel_v1", ["A", "Piv"], ["Out", "PivOut"], _PANEL_SOURCE)


def _compose_kernel():
    return kernel("solve_perm_v1", ["Piv"], ["Out"], _COMPOSE_SOURCE)


def _trsm_kernel():
    return kernel("solve_trsm_v1", ["A"], ["Out"], _TRSM_SOURCE)


def _trailing_sub_kernel():
    return kernel("solve_trailing_sub_v1", ["A", "C"], ["Out"], _TRAILING_SUB_SOURCE)


def _forward_kernel():
    return kernel("solve_forward_v1", ["A", "B", "Perm"], ["Y"], _FORWARD_SOURCE)


def _back_kernel():
    return kernel("solve_back_v1", ["A", "Y"], ["X"], _BACK_SOURCE)


def _fused_solve(a, b, *, batch: int, n: int, k: int):
    return _fused_kernel()(
        inputs=[a, b],
        template=[("N", n), ("K", k), ("T", THREADS)],
        grid=(batch * THREADS, 1, 1),
        threadgroup=(THREADS, 1, 1),
        output_shapes=[(batch, n, n), (batch, n, k)],
        output_dtypes=[mx.float32, mx.float32],
    )[1]


def _blocked_solve(a, b, *, batch: int, n: int, k: int):
    """Blocked right-looking LU plus triangular substitutions."""

    pivots = mx.zeros((batch, n), dtype=mx.uint32)
    panel = _panel_kernel()
    for k0 in range(0, n, BLOCK):
        a, pivots = panel(
            inputs=[a, pivots],
            template=[("N", n), ("K0", k0), ("W", BLOCK)],
            grid=(batch * THREADS, 1, 1),
            threadgroup=(THREADS, 1, 1),
            output_shapes=[(batch, n, n), (batch, n)],
            output_dtypes=[mx.float32, mx.uint32],
        )
        r0 = k0 + BLOCK
        if r0 >= n:
            mx.eval(a, pivots)
            continue
        width = n - r0
        a = _trsm_kernel()(
            inputs=[a],
            template=[("N", n), ("K0", k0), ("C0", r0), ("W", BLOCK), ("M", width)],
            grid=(batch * THREADS, 1, 1),
            threadgroup=(THREADS, 1, 1),
            output_shapes=[(batch, n, n)],
            output_dtypes=[mx.float32],
        )[0]
        mx.eval(a, pivots)
        # L21 and U12 are strided views of the factor; the batched GEMM reads
        # them in place through per-batch element offsets, so no gather copy.
        l21_at = [entry * n * n + r0 * n + k0 for entry in range(batch)]
        u12_at = [entry * n * n + k0 * n + r0 for entry in range(batch)]
        product = _batched_gemm(
            a,
            a,
            _index(l21_at),
            _index(u12_at),
            m=width,
            n=width,
            k=BLOCK,
            lda=n,
            ldb=n,
            batch=batch,
        )
        a = _trailing_sub_kernel()(
            inputs=[a, product],
            template=[("N", n), ("R0", r0), ("C0", r0), ("M", width)],
            grid=(((n * n + 255) // 256) * 256, batch, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(batch, n, n)],
            output_dtypes=[mx.float32],
        )[0]
        mx.eval(a)

    perm = _compose_kernel()(
        inputs=[pivots],
        template=[("N", n)],
        grid=(batch * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(batch, n)],
        output_dtypes=[mx.uint32],
    )[0]
    y = _forward_kernel()(
        inputs=[a, b, perm],
        template=[("N", n), ("K", k)],
        grid=(batch * THREADS, 1, 1),
        threadgroup=(THREADS, 1, 1),
        output_shapes=[(batch, n, k)],
        output_dtypes=[mx.float32],
    )[0]
    return _back_kernel()(
        inputs=[a, y],
        template=[("N", n), ("K", k)],
        grid=(batch * THREADS, 1, 1),
        threadgroup=(THREADS, 1, 1),
        output_shapes=[(batch, n, k)],
        output_dtypes=[mx.float32],
    )[0]


def _solve_metal(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Run the Metal LU solve for an operands pair inside the shape envelope.

    Kept private because :func:`solve_supported` opts out: the measured speed
    never reaches torch's, so the dispatcher must not select this path.
    """

    if not metal_enabled():
        raise RuntimeError("Metal solve needs mlx.core and an MPS device")
    if A.dtype is not torch.float32 or B.dtype is not torch.float32:
        raise ValueError("Metal solve is FP32 only")
    if A.dim() < 2 or B.dim() < 2 or A.shape[-1] != A.shape[-2]:
        raise ValueError("Metal solve needs A[..., n, n] and B[..., n, k]")
    n = int(A.shape[-1])
    if n < MIN_DIM or not aligned(n, BLOCK):
        raise ValueError(f"Metal solve needs n >= {MIN_DIM} and a multiple of {BLOCK}, got {n}")
    if int(B.shape[-2]) != n or A.shape[:-2] != B.shape[:-2]:
        raise ValueError("Metal solve needs matching batch dims and B[..., n, k]")
    if not same_device(A, B):
        raise ValueError("Metal solve needs both operands on one device")

    batch = int(prod(A.shape[:-2])) if A.dim() > 2 else 1
    k = int(B.shape[-1])
    (a, b), _backing = to_mx_many((A, B))
    a = a.reshape(batch, n, n)
    b = b.reshape(batch, n, k)
    if n <= FUSED_MAX:
        x = _fused_solve(a, b, batch=batch, n=n, k=k)
    else:
        x = _blocked_solve(a, b, batch=batch, n=n, k=k)
    return to_torch(x.reshape(B.shape), like=B)


def solve_supported(A: torch.Tensor, B: torch.Tensor, *, left: bool = True) -> bool:
    """Whether the Metal path should replace ``torch.linalg.solve``.

    The only winning envelope is the fused ``solve_ex`` shape: FP32 contiguous
    MPS operands with a 64x64 ``A``, at most eight right-hand sides, a matching
    batch of at most sixteen, and ``left=True``.  That kernel now measures
    faster than ``torch.linalg.solve``; every other shape keeps the torch path.
    The predicate stays cheap and compiles nothing.
    """

    if not left:
        return False
    return solve_ex_supported(A, B, left=True)


def solve(A: torch.Tensor, B: torch.Tensor, *, left: bool = True) -> torch.Tensor:
    """``torch.linalg.solve`` with the Metal fast path when it wins.

    Uses the fused ``solve_ex`` kernel inside its narrow 64x64 envelope and
    raises :class:`ValueError` outside it, where the dispatcher keeps calling
    torch.
    """

    if not solve_supported(A, B, left=left):
        raise ValueError(
            "Metal solve is only enabled for FP32 contiguous MPS operands with "
            "a 64x64 A, at most 8 right-hand sides, a matching batch of at "
            "most 16, and left=True; every other shape stays on torch"
        )
    return solve_ex(A, B, left=True)[0]


__all__ = ["solve", "solve_supported"]
