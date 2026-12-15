# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Inverse of a Cholesky factor and the Hessian inverse-Cholesky factor.

``torch.cholesky_inverse`` inverts a triangular factor with LAPACK's blocked
``potri``; the equivalent here is one divide-and-conquer triangular inverse
(:func:`gptqmodel_torch.linalg.tri_inv.inverse_lower`) followed by the exact
symmetric Gram product ``A^-1 = X^T X`` with ``X = L^-1``.  Both primitives are
JIT Metal kernels built from Python source; this module only chooses the
operand orientation and assembles the result.  The Gram kernel walks only the
lower-triangular tile grid and mirrors each tile, so it does half the GEMM work
and writes an exactly symmetric result in one launch.

The GPT-QModel Hessian factor ``U`` (``U^T U = H^-1``, ``U`` upper) is the
classic ``cholesky -> cholesky_inverse -> cholesky(upper)`` result.  The
anti-diagonal permutation ``P`` gives the exact identity

    ``chol_upper(H^-1) = P @ inv(chol_lower(P H P)) @ P``

so the three-factorization sequence collapses to one Cholesky plus one Metal
triangular inverse.  At 2048 rows the single MPS Cholesky costs ~2.5 ms, more
than the rest of the call, so ``inverse_cholesky_factor`` instead factors
``P H P`` as a blocked 2x2 system: two 1024-row MLX CPU-stream Choleskys plus
exact-FP32 Metal GEMMs and triangular inverses.  ``cholesky_inverse`` still
uses the one-Cholesky form because it receives a factor, not a Hessian.
ATen returns a Cholesky factor as a transposed view whose contiguous buffer
is the *upper* factor; the kernel reads that buffer transposed, which is what
keeps the hand-off zero-copy.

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

import torch

from ._bridge import (
    aligned,
    diagonal_first_nonpositive,
    kernel,
    matrix_ok,
    metal_enabled,
    mx,
    to_mx,
    to_torch,
)
from .gemm import _GEMM_BODY, fp32_gemm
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


#: The final ``X^T X`` product is symmetric, so only the lower-triangular
#: output tiles need the full K loop.  The kernel below reuses the exact GEMM
#: inner loop (and therefore the same accumulation order) but decodes a
#: triangular tile grid and mirrors every finished tile, which also folds the
#: ``tril + tril.mT`` symmetrization into the same launch.
_SYM_GRAM_PREFIX = r"""
    // Decode a row-major lower-triangular tile index into (row, col) tiles.
    uint tile = threadgroup_position_in_grid.x;
    uint rowt = uint((sqrt(8.0f * float(tile) + 1.0f) - 1.0f) * 0.5f);
    while ((rowt + 1u) * (rowt + 2u) / 2u <= tile) { rowt += 1u; }
    while (rowt * (rowt + 1u) / 2u > tile) { rowt -= 1u; }
    uint colt = tile - rowt * (rowt + 1u) / 2u;
    uint row0 = rowt * 32u;
    uint col0 = colt * 32u;
"""

_SYM_GRAM_STORE = r"""
    // The four fragments go through one shared tile so the finished block can
    // be written to both triangles (a transposed store for off-diagonal tiles,
    // a mirrored store on the diagonal), keeping the result exactly symmetric
    // without a second full-size pass.
    threadgroup float Ts[32][33];
    simdgroup_store(c00, &Ts[ar * 16u][ac * 16u], 33u);
    simdgroup_store(c01, &Ts[ar * 16u][ac * 16u + 8u], 33u);
    simdgroup_store(c10, &Ts[(ar * 16u + 8u)][ac * 16u], 33u);
    simdgroup_store(c11, &Ts[(ar * 16u + 8u)][ac * 16u + 8u], 33u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint r = idx >> 5;
        uint c = idx & 31u;
        if (rowt == colt && c > r) { continue; }
        float value = Ts[r][c];
        C[(row0 + r) * N + col0 + c] = value;
        C[(col0 + c) * N + row0 + r] = value;
    }
"""


def _sym_gram_source() -> str:
    """The shared GEMM body with a triangular grid and a mirrored store."""

    body = _GEMM_BODY
    old_grid = (
        "    uint row0 = threadgroup_position_in_grid.y * 32u;\n"
        "    uint col0 = threadgroup_position_in_grid.x * 32u;\n"
    )
    if old_grid not in body:  # pragma: no cover - guards a future GEMM rewrite
        raise RuntimeError("sym_gram: GEMM body layout changed")
    body = body.replace(old_grid, _SYM_GRAM_PREFIX)
    body = body[: body.index("    uint r0 = row0 + ar * 16u;")] + _SYM_GRAM_STORE
    return body % {"a": "A", "b": "B", "c": "C"}


def _sym_gram_kernel():
    return kernel("sym_gram_v1", ["A", "B"], ["C"], _sym_gram_source())


def _symmetric_gram(a, b):
    """Return the exactly symmetric ``a @ b`` (with ``b == a.T``) in one launch."""

    n = a.shape[0]
    tiles = n // 32
    return _sym_gram_kernel()(
        inputs=[a, b],
        template=[
            ("K", int(n)),
            ("N", int(n)),
            ("LDA", int(n)),
            ("LDB", int(n)),
            ("BTRANS", False),
            ("NEG", False),
        ],
        grid=((tiles * (tiles + 1) // 2) * 128, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n, n)],
        output_dtypes=[mx.float32],
    )[0]


def _device_ok(tensor: torch.Tensor) -> bool:
    """Whether the bridge can stage ``tensor`` to the Metal device."""

    return tensor.device.type in ("cpu", "mps") and metal_enabled()


def _blocked_inverse_cholesky_factor(H: torch.Tensor) -> "object":
    """Blocked 2x2 construction of the upper inverse-Cholesky factor.

    A single 2048-row ``torch.linalg.cholesky`` costs ~2.5 ms on MPS, while
    the MLX CPU-stream factorization of a 1024-row block is ~0.8 ms.  Writing
    ``P H P = [[A, B^T], [B, C]]`` (``P`` is the anti-diagonal permutation)
    the lower factor is

        ``L11 = chol(A)``
        ``L21 = B @ L11^-T``
        ``S   = C - L21 @ L21^T``
        ``L22 = chol(S)``

    so the two half-size CPU factorizations replace the one large MPS one.
    The inverse-Cholesky factor is ``P L^-1 P``.  Its blocks follow from
    ``Y = L^-1 = [[Y11, 0], [Y21, Y22]]`` with ``Y11 = L11^-1``,
    ``Y22 = L22^-1`` and ``Y21 = -Y22 L21 Y11``:

        ``P L^-1 P = [[J Y22 J, J Y21 J], [0, J Y11 J]]``

    where ``J`` is the anti-identity.  ``Y11`` is already needed for
    ``L21``, so only one extra 1024-row triangular inverse and two GEMMs
    remain.  That is cheaper than assembling the full 2048-row factor and
    inverting it again.

    Everything stays in MLX: the two small factorizations run on the CPU
    stream (LAPACK) and the GEMMs / triangular inverses on Metal.  The
    CPU/GPU stream boundaries are synchronized explicitly; mixing the two
    MLX streams without those barriers deadlocks intermittently.  No torch
    MPS kernel is mixed into this graph.
    """

    n = int(H.shape[0])
    half = n // 2
    # ``P H P`` is one two-axis flip.  Slicing the reversed views avoids
    # materialising the full flipped matrix in torch; MLX fuses the reversal
    # into the CPU-stream copy each Cholesky already needs.
    matrix = to_mx(H)
    a = matrix[half:, half:][::-1, ::-1]
    b = matrix[:half, half:][::-1, ::-1]
    c = matrix[:half, :half][::-1, ::-1]

    l11 = mx.linalg.cholesky(a, stream=mx.cpu)
    _check_cpu_factor(l11)
    y11 = inverse_lower(l11)
    l21 = fp32_gemm(b, y11, transpose_b=True)
    schur = c - fp32_gemm(l21, l21, transpose_b=True)
    # ``schur`` is a Metal result consumed by the CPU stream; synchronize the
    # two streams explicitly before handing it to LAPACK.
    mx.eval(schur)
    mx.synchronize()
    l22 = mx.linalg.cholesky(schur, stream=mx.cpu)
    _check_cpu_factor(l22)
    y22 = inverse_lower(l22)

    # ``J X J`` is a two-axis reversal.  ``mx.contiguous`` materialises the
    # view so the GEMM and the DLPack hand-off see a normal row-major buffer.
    u11 = mx.contiguous(y11[::-1, ::-1])
    u22 = mx.contiguous(y22[::-1, ::-1])
    l21_rev = mx.contiguous(l21[::-1, ::-1])
    u21 = -fp32_gemm(fp32_gemm(u22, l21_rev), u11)

    top = mx.concatenate([u22, u21], axis=1)
    bottom = mx.concatenate(
        [mx.zeros((half, half), dtype=mx.float32), u11], axis=1
    )
    return mx.concatenate([top, bottom], axis=0)


def _check_cpu_factor(factor) -> None:
    """Reject a non-positive-definite CPU-stream Cholesky factor.

    MLX's LAPACK binding returns the partial factor without an ``info``
    probe, so a non-PD block shows up as a non-positive or non-finite
    diagonal entry.  The probe reduces on the MLX CPU stream, which both keeps
    the work off the Metal queue and acts as the explicit CPU-stream barrier
    before the GPU inverse runs; mixing the two streams without it can
    deadlock.
    """

    if diagonal_first_nonpositive(factor) != 0:
        raise torch.linalg.LinAlgError(
            "torch.linalg.cholesky: The factorization could not be completed "
            "because the input is not positive-definite."
        )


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


def _check_diagonal(factor: torch.Tensor, *, op: str) -> None:
    """Reject a zero diagonal, the one singular case ``potri`` reports.

    This is one O(n) reduction; the previous code also scanned the finished
    O(n^2) inverse with ``aminmax``, which cost a measurable fraction of the
    call.  A non-finite factor is already rejected by the caller's Cholesky,
    and a zero diagonal is the only other singularity ``potri`` reports.
    """

    if bool((factor.diagonal() == 0).any()):
        raise torch._C._LinAlgError(
            f"{op}: the factor has a zero diagonal; the input matrix is singular"
        )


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
    _check_diagonal(L, op="cholesky_inverse")

    source, transposed = _lower_source(L, upper=upper)
    # ``inverse_lower`` is lazy; keep ``source`` alive until ``to_torch``
    # evaluates the graph because the DLPack hand-off is zero-copy.
    source_mx = to_mx(source)
    inverse = inverse_lower(source_mx, transposed=transposed)
    inverse_t = mx.contiguous(inverse.T)
    # ``X^T X`` is symmetric, so the fused Gram kernel only walks the lower
    # triangular tile grid and mirrors each finished tile.  That halves the
    # GEMM work and removes the separate ``tril + tril.mT`` pass.
    product = _symmetric_gram(inverse_t, inverse)
    result = to_torch(product, like=L)
    return result


def inverse_cholesky_factor(H: torch.Tensor) -> torch.Tensor:
    """Upper ``U`` with ``U^T U = H^-1``, matching the torch Cholesky sequence.

    Equivalent to ``cholesky(cholesky_inverse(cholesky(H)), upper=True)`` for
    an exactly symmetric positive-definite FP32 ``H``.  The 2048-row case is
    the measured target: a single large Cholesky costs ~2.5 ms on MPS, so the
    factor is built from two 1024-row blocks on MLX's CPU stream and the
    inverse-Cholesky factor is assembled blockwise (see
    :func:`_blocked_inverse_cholesky_factor`).  ``H`` is never modified and
    the result stays on the caller's device/dtype.

    Raises ``ValueError`` outside the envelope (shape, dtype, device, side
    length below 512 or not a multiple of 64, or not exactly symmetric).
    """

    if not inverse_cholesky_factor_supported(H):
        raise ValueError(
            "inverse_cholesky_factor needs an exactly symmetric 2-D square FP32 "
            f"matrix with a side length that is a multiple of {ALIGN} and at "
            f"least {MIN_FACTOR_DIM}, on CPU or MPS with Metal linear algebra available"
        )

    inverse = _blocked_inverse_cholesky_factor(H)
    return to_torch(inverse, like=H)


__all__ = [
    "ALIGN",
    "MIN_FACTOR_DIM",
    "MIN_INVERSE_DIM",
    "cholesky_inverse",
    "cholesky_inverse_supported",
    "inverse_cholesky_factor",
    "inverse_cholesky_factor_supported",
]
