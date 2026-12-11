# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exact-FP32 Metal GEMM, block assembly and diagonal-block inverse.

These are the primitives the higher-level factorization kernels build on.
They are ported from ``gptqmodel.utils.mlx_linalg`` so the standalone
``gptqmodel-torch`` distribution can use them without importing
``gptqmodel``. Every product is built from ``simdgroup_matrix<float>`` tiles
and is bit-identical to torch's CPU FP32 matmul for the shapes it accepts.
"""

from __future__ import annotations

from ._bridge import kernel, mx


#: Tile width of the GEMM kernel and the minimum alignment of the recursion.
BLOCK = 32

#: Width of the diagonal blocks inverted by the divide-and-conquer base case.
INVERSE_BLOCK = 64


_GEMM_BODY = r"""
    uint tid = thread_position_in_threadgroup.x;
    uint sg = tid >> 5;
    uint ar = sg >> 1;
    uint ac = sg & 1u;
    uint row0 = threadgroup_position_in_grid.y * 32u;
    uint col0 = threadgroup_position_in_grid.x * 32u;
    // Row strides are padded to a multiple of four floats so the staging
    // stores below can be 16-byte vector writes; the padding also keeps the
    // simdgroup loads free of bank conflicts.
    threadgroup float As[32][20];
    threadgroup float Bs[16][36];
    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint k0 = 0; k0 < K; k0 += 16u) {
        // One 16-byte load per thread per tile instead of four 4-byte loads.
        // The values and the order they reach the accumulators are unchanged,
        // so the result is bit-identical to the scalar staging it replaces.
        {
            uint r = tid >> 2;
            uint c4 = (tid & 3u) * 4u;
            float4 v = *(const device float4*)&%(a)s[(row0 + r) * LDA + k0 + c4];
            if (NEG) { v = -v; }
            *(threadgroup float4*)&As[r][c4] = v;
        }
        if (BTRANS) {
            // Transposed operand: four consecutive k for one column, scattered
            // into the k-major tile.
            uint n = tid >> 2;
            uint k4 = (tid & 3u) * 4u;
            float4 v = *(const device float4*)&%(b)s[(col0 + n) * LDB + k0 + k4];
            Bs[k4 + 0u][n] = v.x;
            Bs[k4 + 1u][n] = v.y;
            Bs[k4 + 2u][n] = v.z;
            Bs[k4 + 3u][n] = v.w;
        } else {
            uint r = tid >> 3;
            uint c4 = (tid & 7u) * 4u;
            *(threadgroup float4*)&Bs[r][c4] =
                *(const device float4*)&%(b)s[(k0 + r) * LDB + col0 + c4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 16u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &As[ar * 16u][kk], 20u);
            simdgroup_load(a1, &As[ar * 16u + 8u][kk], 20u);
            simdgroup_load(b0, &Bs[kk][ac * 16u], 36u);
            simdgroup_load(b1, &Bs[kk][ac * 16u + 8u], 36u);
            simdgroup_multiply_accumulate(c00, a0, b0, c00);
            simdgroup_multiply_accumulate(c01, a0, b1, c01);
            simdgroup_multiply_accumulate(c10, a1, b0, c10);
            simdgroup_multiply_accumulate(c11, a1, b1, c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint r0 = row0 + ar * 16u;
    uint c0 = col0 + ac * 16u;
    simdgroup_store(c00, &%(c)s[r0 * N + c0], N);
    simdgroup_store(c01, &%(c)s[r0 * N + c0 + 8u], N);
    simdgroup_store(c10, &%(c)s[(r0 + 8u) * N + c0], N);
    simdgroup_store(c11, &%(c)s[(r0 + 8u) * N + c0 + 8u], N);
"""

_GEMM_SOURCE = _GEMM_BODY % {"a": "A", "b": "B", "c": "C"}

# The batched kernel is the same inner loop with one grid slice per recursion
# node, so each node's tiles accumulate in exactly the order (and therefore to
# exactly the same bits) as the single-matrix GEMM the recursion used to issue
# once per node.  ``NEG`` folds the ``-1`` of ``corner = -(right @ cross) @ left``
# into the operand staging: a sign flip is exact, so negating the left factor
# produces the identical result to negating the product.
_BATCHED_GEMM_SOURCE = (
    r"""
    uint batch = threadgroup_position_in_grid.z;
    const device float* Ab = A + IA[batch];
    const device float* Bb = B + IB[batch];
    device float* Cb = C + ulong(batch) * M * N;
"""
    + _GEMM_BODY % {"a": "Ab", "b": "Bb", "c": "Cb"}
)

_BATCHED_ASSEMBLE_SOURCE = r"""
    // One grid slice per recursion node, so a whole level of the recursion
    // assembles in a single launch instead of one launch per node.
    uint batch = threadgroup_position_in_grid.z;
    uint index = thread_position_in_grid.x;
    if (index >= W * W) return;
    const device float* Lb = Left + IL[batch];
    const device float* Cb = Corner + ulong(batch) * H2 * H1;
    const device float* Rb = Right + IR[batch];
    device float* Outb = Out + ulong(batch) * W * W;
    uint row = index / W;
    uint col = index % W;
    float value = 0.0f;
    if (row < H1) {
        if (col < H1) value = Lb[row * H1 + col];
    } else if (col < H1) {
        value = Cb[(row - H1) * H1 + col];
    } else {
        value = Rb[(row - H1) * H2 + (col - H1)];
    }
    Outb[index] = value;
"""

_BLOCK_INVERSE_SOURCE = r"""
    // One threadgroup per BxB diagonal block.  Lane j owns column j of the
    // inverse, so the forward substitution never crosses lanes.  Only the
    // factor needs staging; the column is lane-private and stays in registers.
    // That halves the threadgroup footprint, which is what lets B double: the
    // original formulation needed two Bx(B+1) arrays, 33 KB at 64.
    threadgroup float Lm[B][BP];
    float Xm[B];
    uint lane = thread_position_in_threadgroup.x;
    uint blk = threadgroup_position_in_grid.x;
    uint origin = blk * B;
    ulong base = ulong(blk) * B * B;
    for (uint k = lane; k < B * B; k += B) {
        uint r = k / B;
        uint c = k % B;
        // ``T`` reads the factor through its transpose.  ATen returns the
        // Cholesky factor as a transposed view on MPS, so the contiguous
        // buffer holds the *upper* factor and this is what keeps the hand-off
        // to MLX zero-copy.
        uint ar = T ? (origin + c) : (origin + r);
        uint ac = T ? (origin + r) : (origin + c);
        Lm[r][c] = A[ar * STRIDE + ac];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < B; ++i) {
        float acc = (i == lane) ? 1.0f : 0.0f;
        for (uint k = 0; k < i; ++k) acc -= Lm[i][k] * Xm[k];
        Xm[i] = acc / Lm[i][i];
    }
    for (uint r = 0; r < B; ++r) {
        Out[base + ulong(r) * B + lane] = (lane <= r) ? Xm[r] : 0.0f;
    }
"""

_ASSEMBLE_SOURCE = r"""
    // Write the [[left, 0], [corner, right]] block matrix in one pass.  Two
    // concatenations plus a zero block would hold three full-size buffers
    // alive per recursion node, and the whole inverse graph is evaluated at
    // once, so those copies dominate the peak footprint.
    //
    // ``REV`` writes the same values reversed on both axes, which is the
    // anti-diagonal permutation the caller would otherwise apply with a
    // full-size copy after the inverse has been handed back to torch.
    uint index = thread_position_in_grid.x;
    if (index >= W * W) return;
    uint row = index / W;
    uint col = index % W;
    float value = 0.0f;
    if (row < H1) {
        if (col < H1) value = Left[row * H1 + col];
    } else if (col < H1) {
        value = Corner[(row - H1) * H1 + col];
    } else {
        value = Right[(row - H1) * H2 + (col - H1)];
    }
    if (REV) {
        Out[(W - 1u - row) * W + (W - 1u - col)] = value;
    } else {
        Out[index] = value;
    }
"""


def _gemm_kernel():
    return kernel("gemm_v2", ["A", "B"], ["C"], _GEMM_SOURCE)


def _batched_gemm_kernel():
    return kernel("gemm_batch_v1", ["A", "B", "IA", "IB"], ["C"], _BATCHED_GEMM_SOURCE)


def _batched_assemble_kernel():
    return kernel(
        "assemble_batch_v1", ["Left", "Corner", "Right", "IL", "IR"], ["Out"], _BATCHED_ASSEMBLE_SOURCE
    )


def _block_inverse_kernel():
    return kernel("block_inverse_v3", ["A"], ["Out"], _BLOCK_INVERSE_SOURCE)


def _assemble_kernel():
    return kernel("assemble_v2", ["Left", "Corner", "Right"], ["Out"], _ASSEMBLE_SOURCE)


def _assemble_blocks(left, corner, right, *, reverse: bool = False):
    """Assemble ``[[left, 0], [corner, right]]`` in a single launch.

    ``reverse`` writes the result mirrored on both axes, so the caller never
    has to materialise the anti-diagonal permutation as a second buffer.
    """

    width = left.shape[0] + right.shape[0]
    return _assemble_kernel()(
        inputs=[left, corner, right],
        template=[
            ("W", int(width)),
            ("H1", int(left.shape[0])),
            ("H2", int(right.shape[0])),
            ("REV", bool(reverse)),
        ],
        grid=((width * width + 255) // 256 * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(width, width)],
        output_dtypes=[mx.float32],
    )[0]


def _index(offsets):
    """Pack element offsets for a batched launch.

    The offsets are absolute element indices into the operand buffer, which
    lets one launch read a level's blocks out of the stacked arrays they
    already live in: gathering them into fresh contiguous operands would cost
    exactly the copies the batching is there to remove.
    """

    return mx.array([int(offset) for offset in offsets], dtype=mx.uint32)


def _batched_gemm(
    a,
    b,
    ia,
    ib,
    *,
    m: int,
    n: int,
    k: int,
    lda: int,
    ldb: int,
    batch: int,
    transpose_b: bool = False,
    negate: bool = False,
):
    """One launch for ``batch`` independent ``m x k @ k x n`` products."""

    _check_gemm_strides(lda, ldb)
    return _batched_gemm_kernel()(
        inputs=[a, b, ia, ib],
        template=[
            ("K", int(k)),
            ("N", int(n)),
            ("M", int(m)),
            ("LDA", int(lda)),
            ("LDB", int(ldb)),
            ("BTRANS", bool(transpose_b)),
            ("NEG", bool(negate)),
        ],
        grid=((n // 32) * 128, m // 32, batch),
        threadgroup=(128, 1, 1),
        output_shapes=[(batch, m, n)],
        output_dtypes=[mx.float32],
    )[0]


def _assemble_batched(left, corner, right, il, ir, *, h1: int, h2: int, batch: int):
    """One launch for ``batch`` copies of ``[[left, 0], [corner, right]]``."""

    width = h1 + h2
    return _batched_assemble_kernel()(
        inputs=[left, corner, right, il, ir],
        template=[("W", int(width)), ("H1", int(h1)), ("H2", int(h2))],
        grid=((width * width + 255) // 256 * 256, 1, batch),
        threadgroup=(256, 1, 1),
        output_shapes=[(batch, width, width)],
        output_dtypes=[mx.float32],
    )[0]


def _check_gemm_strides(lda: int, ldb: int) -> None:
    """Reject row strides the vectorized staging cannot address.

    The kernel stages each operand with 16-byte ``float4`` loads, so a row has
    to start on a four-float boundary. Every caller already satisfies this
    (``K`` is a multiple of 16 and the block widths are multiples of 64); the
    check is here so a future caller cannot silently misread a matrix.
    """

    if lda % 4 or ldb % 4:
        raise ValueError(
            f"fp32_gemm needs row strides that are multiples of 4, got LDA={lda} LDB={ldb}"
        )


def fp32_gemm(a, b, *, transpose_b: bool = False):
    """Return ``a @ b`` (or ``a @ b.T``) in true FP32 on Metal.

    The result is bit-identical to ``torch`` CPU FP32 matmul, which is what
    makes it safe inside a factorization.  ``M`` and ``N`` must be multiples
    of 32 and ``K`` a multiple of 16.
    """

    m, k = a.shape
    if transpose_b:
        n, ldb = b.shape
    else:
        n, ldb = b.shape[1], b.shape[1]
    if m % 32 or n % 32 or k % 16:
        raise ValueError(
            f"fp32_gemm needs M,N multiples of 32 and K a multiple of 16, got {m}x{k}x{n}"
        )
    lda = int(a.shape[1])
    _check_gemm_strides(lda, int(ldb))
    return _gemm_kernel()(
        inputs=[a, b],
        template=[
            ("K", int(k)),
            ("N", int(n)),
            ("LDA", lda),
            ("LDB", int(ldb)),
            ("BTRANS", bool(transpose_b)),
            ("NEG", False),
        ],
        grid=((n // 32) * 128, m // 32, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[mx.float32],
    )[0]


def inverse_diagonal_blocks(lower, *, width: int = BLOCK, transposed: bool = False):
    """Invert every ``width``-wide diagonal block of a lower factor in one launch.

    Returns the packed ``(n // width, width, width)`` inverses.  Keeping them
    packed avoids materializing an ``n x n`` block-diagonal matrix that is
    almost entirely zeros.

    ``transposed`` means ``lower`` holds the transpose of that factor, which is
    how the Cholesky hand-off avoids a full-size copy: ATen returns the factor
    as a transposed view, so its contiguous buffer is the upper factor.
    """

    n = lower.shape[0]
    if n % width:
        raise ValueError(f"matrix size must be a multiple of {width}, got {n}")
    if width > INVERSE_BLOCK:
        raise ValueError(f"block width must not exceed {INVERSE_BLOCK}, got {width}")
    blocks = n // width
    packed = _block_inverse_kernel()(
        inputs=[lower],
        template=[
            ("B", int(width)),
            ("BP", int(width) + 1),
            ("STRIDE", int(n)),
            ("T", bool(transposed)),
        ],
        grid=(blocks * width, 1, 1),
        threadgroup=(width, 1, 1),
        output_shapes=[(blocks, width, width)],
        output_dtypes=[mx.float32],
    )[0]
    return packed
