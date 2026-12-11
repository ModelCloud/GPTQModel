# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Inverse of a Cholesky factor and the Hessian inverse-Cholesky factor.

``torch.cholesky_inverse`` inverts a triangular factor with LAPACK's blocked
``potri``; the equivalent here is one divide-and-conquer triangular inverse
(:func:`gptqmodel_torch.linalg.tri_inv.inverse_lower`) followed by one exact
FP32 GEMM, ``A^-1 = X^T X`` with ``X = L^-1``.  Both primitives are JIT Metal
kernels built from Python source; this module only chooses the operand
orientation and assembles the result.

The GPT-QModel Hessian factor ``U`` (``U^T U = H^-1``, ``U`` upper) is the
classic ``cholesky -> cholesky_inverse -> cholesky(upper)`` result.  The
anti-diagonal permutation ``P`` gives the exact identity

    ``chol_upper(H^-1) = P @ inv(chol_lower(P H P)) @ P``

so the three-factorization sequence collapses to one Cholesky plus one Metal
triangular inverse.  The reversal is folded into the inverse kernel's final
assembly, so it needs no extra full-size buffer.  ATen returns a Cholesky
factor as a transposed view whose contiguous buffer is the *upper* factor;
the kernel reads that buffer transposed, which is what keeps the hand-off
zero-copy.

The blocked/recursive inversion used here is the standard one described in
Golub & Van Loan, *Matrix Computations* (4th ed., section 3.2).  A recent GPU
study of blocked triangular inversion is E. Zhang, "Accurate Products,
Inaccurate Inverse: Emulated FP64 BLAS in Blocked Triangular Inversion",
arXiv:2611.31030 (2026), https://arxiv.org/abs/2611.31030 ; NVIDIA's
``cuSOLVER`` ``trtri`` documentation is a public implementation reference:
https://docs.nvidia.com/cuda/cusolver/index.html .  The Metal source in this
package is a clean-room implementation of that math.
"""

from __future__ import annotations

import math

import torch

from ._bridge import (
    aligned,
    matrix_ok,
    metal_enabled,
    mx,
    to_mx,
    to_torch,
)
from .gemm import fp32_gemm
from .tri_inv import inverse_lower


#: Smallest factor inverted by the Metal path.  Below this the torch MPS/CPU
#: call wins on launch overhead alone (measured on Apple silicon: 0.66-1.03x at
#: 512-768 rows, 1.32-1.59x from 1024), so the envelope starts where the
#: recursion's fewer, wider GEMMs pay for the extra hand-off.
MIN_INVERSE_DIM = 1024

#: Smallest Hessian whose inverse-Cholesky factor is built on Metal.  The
#: reversal identity collapses three factorizations to one Cholesky plus one
#: triangular inverse, which already beats the torch sequence at 512 rows
#: (measured 1.05-1.32x) and grows to 1.8-3.2x by 2048.
MIN_FACTOR_DIM = 512

#: The recursion and the GEMM both require a tile-aligned side length.  The
#: measured envelope is multiples of 64; 32-aligned widths in between can
#: lose to torch on the batched recursion's narrower blocks.
ALIGN = 64


def _device_ok(tensor: torch.Tensor) -> bool:
    """Whether the bridge can stage ``tensor`` to the Metal device."""

    return tensor.device.type in ("cpu", "mps") and metal_enabled()


def _envelope(tensor: torch.Tensor, *, minimum: int) -> bool:
    """Cheap shape/dtype/device part of the supported envelope."""

    if tensor.dtype is not torch.float32:
        return False
    if not matrix_ok(tensor, dims=2, square=True):
        return False
    n = tensor.shape[0]
    if n < minimum or not aligned(n, ALIGN):
        return False
    return _device_ok(tensor)


def _symmetric(tensor: torch.Tensor) -> bool:
    """Whether ``tensor`` is exactly symmetric.

    The reversal identity reads the mirrored triangle of ``H``, so it is only
    equivalent to the torch sequence for an exactly symmetric matrix.  This is
    a value scan, not a shape check; it is the one predicate here that touches
    the data.
    """

    return bool(torch.equal(tensor, tensor.mT))


def cholesky_inverse_supported(L: torch.Tensor, *, upper: bool = False) -> bool:
    """Whether :func:`cholesky_inverse` accepts ``L`` on this host.

    Accepts 2-D square FP32 tensors with a side length that is a positive
    multiple of 64 and at least 1024, on CPU or MPS, when MLX and MPS are
    available.  ``upper``
    does not change the shape envelope; it selects which triangle is read.
    """

    del upper  # both orientations share the same envelope
    return _envelope(L, minimum=MIN_INVERSE_DIM)


def inverse_cholesky_factor_supported(H: torch.Tensor) -> bool:
    """Whether :func:`inverse_cholesky_factor` accepts ``H`` on this host.

    ``H`` must be a 2-D square, exactly symmetric FP32 matrix with a side
    length that is a multiple of 64 and at least 512.  CPU and MPS operands
    are accepted; the CPU operand is staged to the shared Apple memory pool.
    """

    if not _envelope(H, minimum=MIN_FACTOR_DIM):
        return False
    return _symmetric(H)


def _lower_source(factor: torch.Tensor, *, upper: bool) -> tuple[torch.Tensor, bool]:
    """Return a contiguous buffer plus whether it holds the lower factor's transpose.

    ``inverse_lower(..., transposed=True)`` inverts the lower factor whose
    transpose is the contiguous buffer.  ATen's Cholesky returns the lower
    factor as a ``(1, n)``-strided view, so ``factor.mT`` is the contiguous
    upper buffer and the hand-off copies nothing.  A caller that passes an
    ordinary contiguous factor takes the straight branch instead.
    """

    if upper:
        # ``factor`` is U with A = U^T U; invert its transpose, L = U^T.
        if factor.is_contiguous():
            return factor, True
        if factor.mT.is_contiguous():
            return factor.mT, False
        return factor.mT.contiguous(), False
    if factor.is_contiguous():
        return factor, False
    if factor.mT.is_contiguous():
        return factor.mT, True
    return factor.contiguous(), False


def _zero_diagonal(factor: torch.Tensor) -> bool:
    """Whether the factor has a zero diagonal, which ``potri`` rejects."""

    return bool((factor.diagonal() == 0).any())


def _finite(tensor: torch.Tensor) -> bool:
    """Whether every element is finite, without materialising a bool matrix."""

    low, high = tensor.aminmax()
    return math.isfinite(float(low)) and math.isfinite(float(high))


def _symmetrize_lower(result: torch.Tensor) -> torch.Tensor:
    """Mirror the lower triangle so the result is exactly symmetric.

    ``potri`` returns an exactly symmetric matrix; the two GEMM triangles here
    differ in accumulation order by a few ulps, so copy one triangle over the
    other the way LAPACK does.
    """

    lower = torch.tril(result)
    return lower + lower.mT - torch.diag_embed(lower.diagonal())


def cholesky_inverse(L: torch.Tensor, *, upper: bool = False) -> torch.Tensor:
    """Inverse of ``L @ L.mT`` (or ``L.mT @ L`` when ``upper``), matching torch.

    ``L`` is a 2-D square FP32 Cholesky factor whose unused triangle is
    ignored, exactly as ``torch.cholesky_inverse`` does.  The result is
    returned on the caller's device and dtype; ``L`` is never modified.

    Raises ``ValueError`` outside the supported envelope and
    ``torch._C._LinAlgError`` when the factor has a zero diagonal, mirroring
    the torch failure mode.
    """

    if not cholesky_inverse_supported(L, upper=upper):
        raise ValueError(
            "cholesky_inverse needs a 2-D square FP32 factor with a side length "
            f"that is a multiple of {ALIGN} and at least {MIN_INVERSE_DIM}, on "
            "CPU or MPS with Metal linear algebra available"
        )
    if _zero_diagonal(L):
        raise torch._C._LinAlgError(
            "cholesky_inverse: the factor has a zero diagonal; the input matrix is singular"
        )

    source, transposed = _lower_source(L, upper=upper)
    # ``inverse_lower`` is lazy; keep ``source`` alive until ``to_torch``
    # evaluates the graph because the DLPack hand-off is zero-copy.
    inverse = inverse_lower(to_mx(source), transposed=transposed)
    inverse_t = mx.contiguous(inverse.T)
    product = fp32_gemm(inverse_t, inverse)
    result = _symmetrize_lower(to_torch(product, like=L))
    if not _finite(result):
        raise torch._C._LinAlgError("cholesky_inverse: non-finite inverse")
    return result


def inverse_cholesky_factor(H: torch.Tensor) -> torch.Tensor:
    """Upper ``U`` with ``U^T U = H^-1``, matching the torch Cholesky sequence.

    Equivalent to ``cholesky(cholesky_inverse(cholesky(H)), upper=True)`` for
    an exactly symmetric positive-definite FP32 ``H``, but computed with one
    Cholesky and one Metal triangular inverse using the reversal identity.
    ``H`` is never modified and the result stays on the caller's device/dtype.

    Raises ``ValueError`` outside the envelope (shape, dtype, device, side
    length below 512 or not a multiple of 64, or not exactly symmetric).
    """

    if not inverse_cholesky_factor_supported(H):
        raise ValueError(
            "inverse_cholesky_factor needs an exactly symmetric 2-D square FP32 "
            f"matrix with a side length that is a multiple of {ALIGN} and at "
            f"least {MIN_FACTOR_DIM}, on CPU or MPS with Metal linear algebra available"
        )

    # ``P H P`` is one two-axis flip; the factor of that matrix is the lower
    # factor of the mirrored problem.  ATen hands it back transposed, so
    # ``factor.mT`` is the contiguous upper buffer the kernel wants.
    factor = torch.linalg.cholesky(H.flip((0, 1)))
    source = factor.mT
    if not source.is_contiguous():
        source = source.contiguous()
    inverse = inverse_lower(to_mx(source), reverse=True, transposed=True)
    result = to_torch(inverse, like=H)
    if not _finite(result):
        # ``cholesky_inverse`` raises on a singular factor; propagate the same
        # failure mode so damp-retry callers see an identical contract.
        raise torch._C._LinAlgError("inverse_cholesky_factor: non-finite inverse")
    return result


__all__ = [
    "ALIGN",
    "MIN_FACTOR_DIM",
    "MIN_INVERSE_DIM",
    "cholesky_inverse",
    "cholesky_inverse_supported",
    "inverse_cholesky_factor",
    "inverse_cholesky_factor_supported",
]
