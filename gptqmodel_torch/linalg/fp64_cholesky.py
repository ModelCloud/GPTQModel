# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Cholesky factorization of a host-resident FP64 SPD matrix.

CPTC YAQA whitens its Hessian sketch in FP64 and then factors it; at MoE
hidden width that is eighteen 2048x2048 factorizations per model, and
``torch.linalg.cholesky`` is the single largest term in ``block_feedback``.

Why FP64 cannot be approximated
-------------------------------
The trailing update ``A22 -= L21 L21.T`` subtracts two nearly equal
quantities: ``A22`` collapses to the damping floor while ``L21 L21.T`` stays
order one. A reduced-precision GEMM therefore loses its low bits exactly
where they matter. Measured on an M5 Ultra, a blocked factorization whose
only reduced-precision step was that update returned a factor 1.5e-3 off
torch at n=2048 (torch FP32 is 2.5e-6); splitting operands into FP16 or FP32
limbs and recombining in FP64 did not help, because MLX's GEMM accumulates
in FP32 and that accumulator, not the split, sets the error floor. The
emulated-FP64 GEMM measured 4.7e-4 (FP16 limbs) and 7.2e-4 (FP32 limbs)
against torch's exact result, and was slower than torch FP64 to begin with.

So the only viable win is a *better-shaped* exact FP64 factorization.

What wins
---------
MLX's CPU stream runs real FP64 and its LAPACK-backed ``cholesky`` beats
torch's below 2048 rows (1536: 1.54x, 1024: 1.21x), while
``mx.linalg.cholesky`` is nondeterministically corrupt from 2048 rows up
(MLX 0.32.2: hundreds to thousands of NaNs for one input, varying per run).
Above that size this module factors in blocks instead:

* the diagonal block by ``mx.linalg.cholesky`` (kept at or below
  ``DIRECT_MAX``, safely inside the exact range),
* the panel as ``A21 @ tri_inv(L11).T``, which is a GEMM and measured 6.07 ms
  -> 3.4 ms cheaper than ``solve_triangular`` at 768x1280,
* the trailing update as ``A22 - L21 @ L21.T``.

The factorization walks down the trailing submatrix instead of recursing into
a tree of concatenated factors.  Each level factors only the diagonal block
that fits in ``DIRECT_MAX``, writes that block and its panel straight into the
torch output, and replaces the working matrix with the smaller trailing block.
That drops the previous full-size concatenation, per-block torch staging
copies, and the stack of parent workspaces.  The output's upper triangle is
cleared once at the end with ``tril_`` rather than allocated as zero padding.

Measured end to end, torch tensor in and torch tensor out (M5 Ultra, MLX
0.32.2, torch 2.17 nightly): 2048 1.92x, 3072 1.82x, 4096 1.91x.
Reconstruction error is ~1e-15 relative at every size.

The window below 2048 is deliberately left to torch. It is not monotonic:
1536 measures 1.31x and 512 measures 1.20x, but 768 and 1024 are a wash
(1.00-1.01x) and 1664-1920 lose (0.65-0.82x) because a blocked factorization
only amortises once the trailing update is large. Gating on a single floor
therefore starts where the win is unambiguous.

Only a square host FP64 matrix at or above ``MIN_DIM`` is handled here;
everything else leaves :func:`fp64_cholesky_supported` false. CUDA, ROCm and
NPU tensors keep torch's own FP64 solver, which is why the gate is on
``device.type == "cpu"`` and never on dtype alone.
"""

from __future__ import annotations

import ctypes

import torch

from ._bridge import metal_enabled, mx


#: Smallest size where the MLX path beats ``torch.linalg.cholesky`` once the
#: transfers are included. Below this the two are within measurement noise, or
#: the blocked shape has not yet amortised (see the module docstring).
MIN_DIM = 2048

#: Largest block handed to ``mx.linalg.cholesky``. MLX 0.32.2 is exact to 1920
#: rows and corrupt from 2048, so this stays well inside the exact range.
DIRECT_MAX = 1536

#: Split point for the blocked path. Measured across 2048/3072/4096; 1024 is
#: consistently slower (larger panel, larger trailing update).
BLOCK = 896


def _to_mx(matrix: torch.Tensor):
    """Return an MLX FP64 array on the CPU stream, without NumPy or DLPack."""

    matrix = matrix.detach().to("cpu").contiguous()
    shape = tuple(matrix.shape)
    nbytes = matrix.numel() * matrix.element_size()
    if nbytes == 0:
        return mx.zeros(shape, dtype=mx.float64)
    # MLX copies the host buffer and never aliases it, so it may die at once.
    buffer = (ctypes.c_char * nbytes).from_address(matrix.data_ptr())
    with mx.stream(mx.cpu):
        array = mx.view(mx.array(memoryview(buffer), dtype=mx.uint8), dtype=mx.float64)
        array = array.reshape(shape)
        mx.eval(array)
    return array


def _copy_into(array, out: torch.Tensor, row: int, col: int) -> None:
    """Copy an evaluated MLX FP64 block into ``out[row:, col:]`` without a staging tensor."""

    array = mx.contiguous(array)
    height, width = (int(dim) for dim in array.shape)
    if height == 0 or width == 0:
        return
    view = memoryview(array)
    try:
        source = ctypes.addressof((ctypes.c_char * view.nbytes).from_buffer(view))
        destination = out.data_ptr() + (row * out.shape[1] + col) * 8
        row_stride = out.shape[1] * 8
        row_bytes = width * 8
        for index in range(height):
            ctypes.memmove(
                destination + index * row_stride,
                source + index * row_bytes,
                row_bytes,
            )
    finally:
        del view


def _split(n: int) -> int:
    """Return the diagonal-block size for an ``n``-row factorization.

    Both resulting blocks are kept at or below ``DIRECT_MAX`` when possible so
    the recursion bottoms out after one level; otherwise ``BLOCK`` is used and
    the trailing block recurses.
    """

    low = max(1, n - DIRECT_MAX)
    high = min(n - 1, DIRECT_MAX)
    if low > high:
        return min(BLOCK, n // 2)
    return max(low, min(BLOCK, high))


def _factor_into(matrix, out: torch.Tensor) -> None:
    """Factor ``matrix`` into ``out`` with one shrinking trailing workspace."""

    work = matrix
    offset = 0
    with mx.stream(mx.cpu):
        while int(work.shape[0]) > DIRECT_MAX:
            size = int(work.shape[0])
            split = _split(size)
            upper = mx.linalg.cholesky(work[:split, :split])
            mx.eval(upper)
            _copy_into(upper, out, offset, offset)
            inverse = mx.linalg.tri_inv(upper)
            del upper
            panel = mx.matmul(work[split:, :split], inverse.T)
            mx.eval(panel)
            del inverse
            _copy_into(panel, out, offset + split, offset)
            trailing = work[split:, split:] - mx.matmul(panel, panel.T)
            mx.eval(trailing)
            del panel, work
            work = trailing
            offset += split

        factor = mx.linalg.cholesky(work)
        mx.eval(factor)
        _copy_into(factor, out, offset, offset)
        del factor, work


def fp64_cholesky_supported(matrix: torch.Tensor) -> bool:
    """Whether :func:`fp64_cholesky` handles ``matrix`` on the MLX path.

    Host FP64 only. A CUDA/ROCm/NPU matrix keeps torch's own FP64 solver, and
    MLX has no FP64 GPU path to offer there in any case.
    """

    if not metal_enabled() or not torch.is_tensor(matrix):
        return False
    if matrix.device.type != "cpu" or matrix.dtype is not torch.float64:
        return False
    if matrix.dim() != 2 or matrix.shape[0] != matrix.shape[1]:
        return False
    return int(matrix.shape[0]) >= MIN_DIM


def fp64_cholesky(matrix: torch.Tensor) -> torch.Tensor:
    """Lower Cholesky factor of a host FP64 SPD matrix.

    Equivalent to ``torch.linalg.cholesky``; callers should gate on
    :func:`fp64_cholesky_supported` so smaller matrices and other devices keep
    torch's solver. A non-finite result (a singular input, or an MLX kernel
    defect) is re-raised through torch so the caller sees torch's error.
    """

    n = int(matrix.shape[0])
    out = torch.empty((n, n), dtype=torch.float64)
    _factor_into(_to_mx(matrix), out)
    out.tril_()
    if not bool(torch.isfinite(out).all()):
        # Never hand a corrupt factor to the quantizer; let torch decide
        # whether the input is singular and raise its own error.
        return torch.linalg.cholesky(matrix)
    return out


__all__ = [
    "BLOCK",
    "DIRECT_MAX",
    "MIN_DIM",
    "fp64_cholesky",
    "fp64_cholesky_supported",
]
