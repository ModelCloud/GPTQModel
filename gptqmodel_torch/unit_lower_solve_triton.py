# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Unit lower-triangular solve for the chunked gated delta rule in Triton.

``unit_lower_solve(system, rhs)`` equals
``torch.linalg.solve_triangular(system, rhs, upper=False, unitriangular=True)``.
Only the strict lower triangle of ``system`` is read; the diagonal is taken
as one. One program solves a ``[C, C]`` system for a block of ``rhs`` columns
by forward substitution, keeping the solution in registers. All arithmetic is
FP32 FMA, so rounding follows a substitution (trsm) rather than a tensor-core
inverse.

The kernels call no cuBLAS, cuSOLVER or MAGMA routine, so they allocate no
library workspace outside PyTorch's caching allocator; every buffer comes from
PyTorch. Backward is ``dB = L^-T dX`` (back substitution) and
``dL = -strict_lower(dB X^T)``.

Importing this module requires Triton. Callers that treat Triton as optional
import it lazily (see ``gptqmodel_torch.qwen_delta``).
"""

from __future__ import annotations

import threading

import torch
import triton
import triton.language as tl


__all__ = ["unit_lower_solve", "unit_lower_solve_supported"]


# Right-hand-side columns per program and warps for each direction (tuned on
# H100 for 32 heads x 64 chunks of 64 x 64 systems with 128 rhs columns).
_BLOCK_COLUMNS, _WARPS = 64, 2
_BLOCK_COLUMNS_BACKWARD, _WARPS_BACKWARD = 64, 2

# libtriton's compiler is not free-thread safe: two threads missing the same
# kernel cache entry abort the process under PYTHON_GIL=0. This package ships
# standalone, so it cannot use gptqmodel.utils.triton_jit; serialize launches
# (and with them, the first compile of each specialization) here instead.
_LAUNCH_LOCK = threading.Lock()


@triton.jit
def cutlass_forward_kernel(L, B, X, D, C: tl.constexpr, BD: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    rows = tl.arange(0, C)
    cols = tl.program_id(1) * BD + tl.arange(0, BD)
    column_mask = cols < D
    tile = rows[:, None] * D + cols[None, :]
    x = tl.load(B + n * C * D + tile, mask=column_mask[None, :], other=0.0)
    lower = L + n * C * C
    for i in range(1, C):
        # Row i of the strict lower triangle. Rows >= i of x still hold b, and
        # the mask zeroes their coefficients.
        a = tl.load(lower + i * C + rows, mask=rows < i, other=0.0)
        xi = tl.sum(a[:, None] * x, axis=0)
        x = tl.where(rows[:, None] == i, x - xi[None, :], x)
    tl.store(X + n * C * D + tile, x, mask=column_mask[None, :])


@triton.jit
def cutlass_backward_kernel(L, X, G, GB, GL, D, N, C: tl.constexpr, BD: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    block_col = tl.program_id(1).to(tl.int64)
    rows = tl.arange(0, C)
    cols = tl.program_id(1) * BD + tl.arange(0, BD)
    column_mask = cols < D
    tile = rows[:, None] * D + cols[None, :]
    g = tl.load(G + n * C * D + tile, mask=column_mask[None, :], other=0.0)
    lower = L + n * C * C
    # dB = L^-T dX by back substitution: dB_i = dX_i - sum_{j>i} L[j, i] dB_j.
    for k in range(1, C):
        i = C - 1 - k
        a = tl.load(lower + rows * C + i, mask=rows > i, other=0.0)
        gi = tl.sum(a[:, None] * g, axis=0)
        g = tl.where(rows[:, None] == i, g - gi[None, :], g)
    tl.store(GB + n * C * D + tile, g, mask=column_mask[None, :])
    x = tl.load(X + n * C * D + tile, mask=column_mask[None, :], other=0.0)
    # This column block's share of dL = -strict_lower(dB X^T); blocks are summed by the caller.
    gl = -tl.dot(g, tl.trans(x), input_precision="ieee")
    square = rows[:, None] * C + rows[None, :]
    tl.store(GL + (block_col * N + n) * C * C + square, tl.where(rows[:, None] > rows[None, :], gl, 0.0))


def unit_lower_solve_supported(system: torch.Tensor, rhs: torch.Tensor) -> bool:
    """Return whether :func:`unit_lower_solve` accepts these operands.

    The kernels need FP32 operands on one NVIDIA CUDA device and a square
    power-of-two system of at least 16 rows (``tl.arange`` and ``tl.dot``
    bounds). ROCm is not qualified for these kernels.
    """

    if system.dim() < 2 or rhs.dim() < 2:
        return False
    chunk = system.shape[-1]
    return (
        system.device.type == "cuda"
        and torch.version.hip is None
        and rhs.device == system.device
        and system.dtype == torch.float32
        and rhs.dtype == torch.float32
        and system.shape[-2] == chunk
        and rhs.shape[-2] == chunk
        and chunk >= 16
        and chunk & (chunk - 1) == 0
    )


def _block_columns(width: int, block: int) -> int:
    return min(block, max(16, triton.next_power_of_2(width)))


class _UnitLowerSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, system, rhs):
        chunk, width = system.shape[-1], rhs.shape[-1]
        batch = torch.broadcast_shapes(system.shape[:-2], rhs.shape[:-2])
        lower = system.expand(*batch, chunk, chunk).contiguous()
        b = rhs.expand(*batch, chunk, width).contiguous()
        x = torch.empty_like(b)
        systems = lower.numel() // (chunk * chunk)
        block = _block_columns(width, _BLOCK_COLUMNS)
        grid = (systems, triton.cdiv(width, block))
        if systems and width:
            with torch.cuda.device(system.device), _LAUNCH_LOCK:
                cutlass_forward_kernel[grid](lower, b, x, width, C=chunk, BD=block, num_warps=_WARPS)
        ctx.save_for_backward(lower, x)
        ctx.shapes = (system.shape, rhs.shape)
        return x

    @staticmethod
    def backward(ctx, grad):
        lower, x = ctx.saved_tensors
        system_shape, rhs_shape = ctx.shapes
        chunk, width = x.shape[-2], x.shape[-1]
        g = grad.float().contiguous()
        grad_rhs = torch.empty_like(x)
        systems = lower.numel() // (chunk * chunk)
        block = _block_columns(width, _BLOCK_COLUMNS_BACKWARD)
        parts = triton.cdiv(width, block)
        if not (systems and width):
            return _reduce(torch.zeros_like(lower), system_shape), _reduce(grad_rhs, rhs_shape)
        grad_system = lower.new_empty((parts, *lower.shape))
        with torch.cuda.device(lower.device), _LAUNCH_LOCK:
            cutlass_backward_kernel[(systems, parts)](
                lower, x, g, grad_rhs, grad_system, width, systems, C=chunk, BD=block, num_warps=_WARPS_BACKWARD
            )
        grad_system = grad_system[0] if parts == 1 else grad_system.sum(0)
        return _reduce(grad_system, system_shape), _reduce(grad_rhs, rhs_shape)


def _reduce(grad, shape):
    """Sum a gradient over broadcast batch dimensions back to ``shape``."""

    if grad.shape == shape:
        return grad
    extra = grad.dim() - len(shape)
    grad = grad.sum(dim=tuple(range(extra))) if extra else grad
    dims = tuple(i for i, size in enumerate(shape) if size == 1 and grad.shape[i] != 1)
    return grad.sum(dim=dims, keepdim=True) if dims else grad


def unit_lower_solve(system: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    """``solve_triangular(system, rhs, upper=False, unitriangular=True)`` in Triton.

    Differentiable in both operands. Raises ``ValueError`` for operands that
    :func:`unit_lower_solve_supported` rejects.
    """

    if not unit_lower_solve_supported(system, rhs):
        raise ValueError(
            "unit_lower_solve needs FP32 NVIDIA CUDA operands with a square power-of-two system of at least "
            f"16 rows; got system {tuple(system.shape)} {system.dtype} on {system.device}, "
            f"rhs {tuple(rhs.shape)} {rhs.dtype} on {rhs.device}"
        )
    return _UnitLowerSolve.apply(system, rhs)
