# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Cyclic Jacobi symmetric eigendecomposition of FP32 matrices on Metal.

One threadgroup owns one matrix.  The matrix is symmetrised into a work
buffer, the eigenvector accumulator starts at the identity, and each sweep
applies every rotation of the round-robin tournament schedule once.  A pair
``(p, q)`` is zeroed with the usual Jacobi angle

    tau = (a[q, q] - a[p, p]) / (2 a[p, q])
    t   = sign(tau) / (|tau| + sqrt(1 + tau^2))
    c   = 1 / sqrt(1 + t^2),   s = t c

and the matrix is updated in two passes, ``B = A J`` then ``A' = J^T B``,
while the accumulator takes ``V' = V J``.  Splitting the update matters:
disjoint pairs in one round both touch the entry joining their pivot rows,
so a single row/column pass would drop one of the two rotations.  A fixed
ten sweeps are run (a data-dependent early exit would let lanes leave the
threadgroup at different barriers), then the diagonal is sorted with a serial
selection sort and the eigenvectors are permuted into that order.

The implementation is a clean-room translation of the classic cyclic Jacobi
iteration.  Design references:

* Z. Zhang, Z.-J. Bai, "A mixed precision preconditioned Jacobi method for
  the symmetric eigenvalue problem", arXiv:2211.03339 (rounding analysis and
  the Jacobi sweep structure).
* "Convergence of the Cyclic and Quasi-cyclic Block Jacobi Methods",
  arXiv:1604.05825 (cyclic pivot schedules).
* cuSOLVER, https://docs.nvidia.com/cuda/cusolver/index.html, and MAGMA,
  https://github.com/icl-utk-edu/magma (public descriptions of the GPU
  symmetric eigensolver interface; no source was copied).

Only square FP32 MPS matrices whose dimension is even and in the measured
winning set below take the Metal path.  Everything else falls back to torch.

Measured envelope
-----------------
The prototype was benchmarked best-of-N against ``torch.linalg.eigh`` on this
host (Apple M-series, PyTorch 2.17.0.dev20261209, MPS).  The Metal kernel is
not yet competitive, so :data:`SUPPORTED_DIMS` is empty and every call is an
opt-out (``eigh_supported`` is always ``False``):

    shape   torch path          torch time   Metal time   speedup
    64x64   MPS native eigh     1.80 ms      --            --
    128x128 MPS -> CPU fallback 1.15 ms      ~17.7 ms      0.06x
    192x192 MPS -> CPU fallback 1.91 ms      ~99 ms        0.02x
    256x256 MPS -> CPU fallback 2.77 ms      ~125 ms       0.02x

The kernel remains in the module as the JIT reference implementation, but it
is deliberately not selected until the two-pass parallel Jacobi schedule can
be made faster than the CPU fallback for some measured shape.
"""

from __future__ import annotations

import torch

from ._bridge import (
    kernel,
    matrix_ok,
    metal_enabled,
    mx,
    same_float_dtype,
    to_mx,
    to_torch,
)


#: Dimensions on which the kernel has been measured to beat torch's path.
#: Kept narrow: the predicate is the contract the dispatcher relies on.
SUPPORTED_DIMS = frozenset()

#: Largest dimension the threadgroup-resident sort arrays can hold.
MAX_DIM = 512

#: Fixed sweep count.  A data-dependent early exit would let lanes observe a
#: stale flag and leave the threadgroup at different barriers, so the sweep
#: count is uniform.  Ten sweeps put the off-diagonal norm at round-off for
#: the well-conditioned matrices in the supported envelope.
MAX_SWEEPS = 10


_EIGH_SOURCE = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint batch = threadgroup_position_in_grid.z;
    const device float* Ab = A + ulong(batch) * N * N;
    device float* Wb = W + ulong(batch) * N * N;
    device float* Vb = V + ulong(batch) * N * N;
    device float* wb = w + ulong(batch) * N;
    device int* Pb = P + ulong(batch) * N;

    // Symmetrise from the requested triangle and start V at the identity.
    for (uint k = tid; k < N * N; k += THREADS) {
        uint i = k / N;
        uint j = k % N;
        uint r = LOWER ? (i > j ? i : j) : (i < j ? i : j);
        uint c = LOWER ? (i > j ? j : i) : (i < j ? j : i);
        Wb[k] = Ab[r * N + c];
        Vb[k] = (i == j) ? 1.0f : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_device);

    // Threadgroup scratch for the sorted eigenvalues and the permutation
    // that maps sorted columns back to Jacobi columns.
    threadgroup float ev[MAX_N];
    threadgroup int perm[MAX_N];

    // The tournament schedule: n/2 disjoint pairs per round, n-1 rounds.
    // TPP threads cooperate on each pair, each owning a strided row set.
    uint npairs = N / 2;
    uint tpp = THREADS / npairs;
    uint pair = tid / tpp;
    uint sub = tid % tpp;
    uint m = N - 1;

    for (uint sweep = 0; sweep < MAX_SWEEPS; ++sweep) {
        for (uint round = 0; round < N - 1; ++round) {
            uint p;
            uint q;
            if (pair == 0) {
                p = round;
                q = N - 1;
            } else {
                p = (round + pair) % m;
                q = (round + m - pair) % m;
            }
            if (p > q) {
                uint tmp = p;
                p = q;
                q = tmp;
            }

            float app = Wb[p * N + p];
            float aqq = Wb[q * N + q];
            float apq = Wb[p * N + q];
            float c = 1.0f;
            float s = 0.0f;
            if (fabs(apq) > 1e-30f) {
                float tau = (aqq - app) / (2.0f * apq);
                float t = (tau >= 0.0f ? 1.0f : -1.0f) / (fabs(tau) + sqrt(1.0f + tau * tau));
                c = 1.0f / sqrt(1.0f + t * t);
                s = t * c;
            }
            // Every lane of the pair reads the pivot block above; let those
            // reads retire before the update below overwrites it.
            threadgroup_barrier(mem_flags::mem_device);

            // A round is two passes, B = A J then A' = J^T B.  A one-pass
            // row/column update is only correct when the rotations are
            // applied sequentially: two disjoint pairs both write the entry
            // joining their pivot rows, so the passes must be separated.
            for (uint i = sub; i < N; i += tpp) {
                float x = Wb[i * N + p];
                float y = Wb[i * N + q];
                Wb[i * N + p] = c * x - s * y;
                Wb[i * N + q] = s * x + c * y;
            }
            for (uint i = sub; i < N; i += tpp) {
                float vx = Vb[i * N + p];
                float vy = Vb[i * N + q];
                Vb[i * N + p] = c * vx - s * vy;
                Vb[i * N + q] = s * vx + c * vy;
            }
            threadgroup_barrier(mem_flags::mem_device);
            for (uint i = sub; i < N; i += tpp) {
                float x = Wb[p * N + i];
                float y = Wb[q * N + i];
                Wb[p * N + i] = c * x - s * y;
                Wb[q * N + i] = s * x + c * y;
            }
            threadgroup_barrier(mem_flags::mem_device);
        }
    }

    // Sort the diagonal (selection sort, one lane) and remember the column
    // permutation so the eigenvectors can be reordered in one parallel pass.
    if (tid == 0) {
        for (uint j = 0; j < N; ++j) {
            ev[j] = Wb[j * N + j];
            perm[j] = int(j);
        }
        for (uint j = 0; j < N; ++j) {
            uint best = j;
            for (uint k = j + 1; k < N; ++k) {
                if (ev[k] < ev[best]) best = k;
            }
            if (best != j) {
                float tv = ev[j];
                ev[j] = ev[best];
                ev[best] = tv;
                int tp = perm[j];
                perm[j] = perm[best];
                perm[best] = tp;
            }
            wb[j] = ev[j];
            // Publish the permutation through device memory: a threadgroup
            // array written by one lane and read by the whole group is not
            // reliably fenced by the barrier on every Metal family.
            Pb[j] = perm[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint k = tid; k < N * N; k += THREADS) {
        uint i = k / N;
        uint j = k % N;
        Wb[k] = Vb[i * N + Pb[j]];
    }
"""


def _eigh_kernel():
    return kernel("eigh_jacobi_v1", ["A"], ["W", "V", "w", "P"], _EIGH_SOURCE)


def eigh_supported(matrix: torch.Tensor, *, UPLO: str = "L") -> bool:
    """Whether :func:`eigh` handles ``matrix`` on the Metal path."""

    if not metal_enabled() or not torch.is_tensor(matrix):
        return False
    if matrix.device.type != "mps" or not same_float_dtype(matrix):
        return False
    if matrix.dtype is not torch.float32:
        return False
    if UPLO not in ("L", "U"):
        return False
    if not matrix_ok(matrix, dims=2, square=True):
        return False
    n = int(matrix.shape[-1])
    # Deliberate opt-out: no shape has met the >= 1.0x speed gate yet.
    return n in SUPPORTED_DIMS and n <= MAX_DIM and n % 2 == 0


def eigh(matrix: torch.Tensor, *, UPLO: str = "L") -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(eigenvalues, eigenvectors)`` of a symmetric FP32 matrix.

    Eigenvalues are sorted ascending.  ``UPLO`` selects the triangle that is
    read (``"L"`` lower, ``"U"`` upper), matching :func:`torch.linalg.eigh`.
    The input is never modified.
    """

    if not eigh_supported(matrix, UPLO=UPLO):
        raise ValueError(
            "Metal eigh needs a square FP32 MPS matrix with an even dimension in "
            f"{sorted(SUPPORTED_DIMS)}"
        )

    a = to_mx(matrix)
    n = int(matrix.shape[-1])
    threads = 2 * n
    outputs = _eigh_kernel()(
        inputs=[a],
        template=[
            ("N", int(n)),
            ("MAX_N", int(MAX_DIM)),
            ("MAX_SWEEPS", int(MAX_SWEEPS)),
            ("THREADS", int(threads)),
            ("LOWER", bool(UPLO == "L")),
        ],
        grid=(threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(n, n), (n, n), (n,), (n,)],
        output_dtypes=[mx.float32, mx.float32, mx.float32, mx.int32],
    )
    vectors = to_torch(outputs[0], like=matrix)
    values = to_torch(outputs[2], like=matrix)
    return values, vectors


__all__ = ["eigh", "eigh_supported"]
