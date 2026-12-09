# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exact-FP32 Metal linear algebra for Apple Silicon quantization.

``torch.linalg`` on MPS is a mixed bag.  Apple's Cholesky is quick, but
``cholesky_inverse`` costs about twice as much as the factorization it
inverts, and GPT-QModel spends *both* on every Hessian.  The kernels here
replace the expensive tail of that sequence on Metal.

Accuracy comes first, because this runs inside the quantization solver where
an inexact Hessian factor silently corrupts every weight in the layer.

* ``mx.matmul`` is **not** true FP32 on Apple GPUs: a 4096-wide FP32 product
  is off by ~7.7e-4 relative to FP64, which is far too coarse for a
  factorization.  :func:`fp32_gemm` instead builds every product from
  ``simdgroup_matrix<float>`` tiles and is **bit-identical** to ``torch`` CPU
  FP32 for every shape tested, so a factorization built on it never trades
  precision for speed.
* :func:`inverse_lower` reproduces exactly the same mathematical object as
  ``torch.linalg.solve_triangular(L, I)`` but with a divide-and-conquer
  recursion over dense exact-FP32 GEMMs (2.7x faster than
  ``torch.cholesky_inverse`` on M5 Ultra).
* :func:`inverse_cholesky_factor` returns the GPT-QModel Hessian factor
  ``U`` with ``U^T U = H^-1`` and ``U`` upper triangular -- the object
  produced by the classic ``cholesky -> cholesky_inverse -> cholesky(upper)``
  sequence.  Using the reversal identity

      ``chol_upper(H^-1) = P @ inv(chol_lower(P @ H @ P)) @ P``

  (``P`` the anti-diagonal permutation) turns that three-factorization
  sequence into one Cholesky plus one Metal triangular inverse.  The identity
  is exact: it matches the torch chain to 1e-16 in FP64.

A host (CPU) Hessian uses the same path.  Apple silicon shares one memory pool
between the CPU and the GPU, so staging the matrix to MPS is a page-table
update, and the MPS Cholesky plus the Metal inverse still beat the CPU LAPACK
chain by 5x at 2048 rows and 12x at 4096.
"""

from __future__ import annotations

from functools import lru_cache


try:  # CPU-only hosts must still be able to import the quantization pipeline.
    import mlx.core as mx
except ImportError:  # pragma: no cover - non-Apple installs
    mx = None


#: Smallest Hessian side length where the Metal path beats the torch MPS chain.
MIN_METAL_DIM = 1024

#: Smallest host Hessian staged to MPS.  The staging copy is free but the
#: symmetry check that gates it is a full host scan, so a 1024-row matrix only
#: nets ~1.1x.  From 2048 rows the win is 3.5x and up.
MIN_HOST_METAL_DIM = 2048

#: Env switch to force the pure-torch sequence (``1`` disables the Metal path).
DISABLE_ENV = "GPTQMODEL_DISABLE_MLX_LINALG"


#: Tile width of the GEMM kernel and the minimum alignment of the recursion.
BLOCK = 32

#: Width of the diagonal blocks inverted by the divide-and-conquer base case.
#: Every extra level of recursion costs two GEMM launches per node, and the
#: bottom level at 4096 rows is 128 launches on its own, so the base case is
#: twice the GEMM tile.  The substitution is sequential in the block width, so
#: 64 is where the wider base case stops paying for itself.
INVERSE_BLOCK = 64

#: Smallest factor where retiring the recursion's sub-levels early pays.  The
#: inverse is one lazy graph, so every level below the root stays resident
#: until the final evaluation, and those levels add up to about one more copy
#: of the result.  Forcing the two halves costs one sync: worth it once the
#: factor is this wide, a loss below it.
ROOT_EVAL_MIN_DIM = 4096

#: Widest level merged into batched launches.  The recursion's node count
#: doubles as it narrows, so this covers the levels that hold nearly all of the
#: launches (56 of 63 nodes at 4096 rows) while every block in them stays small
#: -- a quarter of the factor at the widest, 1/8th below that -- which is what
#: lets the batching replace dispatches without holding a full level of
#: workspace.  The wide levels above it have one or two nodes, where a batch
#: saves a launch and costs a full-size copy, so they stay depth-first.
BATCH_SWITCH = 512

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


def _require_mlx():
    if mx is None:  # pragma: no cover - non-Apple installs
        raise RuntimeError("mlx.core is not installed")
    return mx


@lru_cache(maxsize=1)
def _gemm_kernel():
    _require_mlx()
    return mx.fast.metal_kernel(
        name="gptqmodel_mlx_linalg_gemm_v2",
        input_names=["A", "B"],
        output_names=["C"],
        source=_GEMM_SOURCE,
    )


@lru_cache(maxsize=1)
def _batched_gemm_kernel():
    _require_mlx()
    return mx.fast.metal_kernel(
        name="gptqmodel_mlx_linalg_gemm_batch_v1",
        input_names=["A", "B", "IA", "IB"],
        output_names=["C"],
        source=_BATCHED_GEMM_SOURCE,
    )


@lru_cache(maxsize=1)
def _batched_assemble_kernel():
    _require_mlx()
    return mx.fast.metal_kernel(
        name="gptqmodel_mlx_linalg_assemble_batch_v1",
        input_names=["Left", "Corner", "Right", "IL", "IR"],
        output_names=["Out"],
        source=_BATCHED_ASSEMBLE_SOURCE,
    )


@lru_cache(maxsize=1)
def _block_inverse_kernel():
    _require_mlx()
    return mx.fast.metal_kernel(
        name="gptqmodel_mlx_linalg_block_inverse_v3",
        input_names=["A"],
        output_names=["Out"],
        source=_BLOCK_INVERSE_SOURCE,
    )


@lru_cache(maxsize=1)
def _assemble_kernel():
    _require_mlx()
    return mx.fast.metal_kernel(
        name="gptqmodel_mlx_linalg_assemble_v2",
        input_names=["Left", "Corner", "Right"],
        output_names=["Out"],
        source=_ASSEMBLE_SOURCE,
    )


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


def inverse_lower(lower, *, reverse: bool = False, transposed: bool = False):
    """Return ``lower``-inverse for a lower-triangular FP32 factor.

    Uses the divide-and-conquer identity
    ``[[A,0],[B,C]]^-1 = [[A^-1,0],[-C^-1 B A^-1, C^-1]]`` so every step is a
    dense exact-FP32 GEMM; the diagonal blocks come from one batched launch.

    The bottom of the recursion runs *level by level*.  A depth-first walk
    issues three launches per node -- 190 at 4096 rows -- and the bottom levels
    hold almost all of the nodes (64 of the 127 sit at 128 wide), so merging
    the nodes of a level into one batched GEMM pair plus one batched assembly
    removes most of the dispatches.  Above :data:`BATCH_SWITCH` the walk stays
    depth-first, which is what keeps the peak at a single level of workspace:
    the widths where a level would cost a full-size buffer are the ones with
    one or two nodes, where batching saves a launch and costs a copy.

    ``reverse`` returns the anti-diagonal permutation ``P @ X @ P`` of that
    inverse.  It is folded into the outermost assembly, so the reversal costs
    no buffer and no extra launch.

    ``transposed`` means ``lower`` holds the transpose of the factor, which is
    the orientation ATen's Cholesky hands back.  Every read is transposed, so
    the result is the inverse of the factor itself and the call needs no
    full-size copy of it.
    """

    n = lower.shape[0]
    if n % BLOCK:
        raise ValueError(f"matrix size must be a multiple of {BLOCK}, got {n}")
    base = INVERSE_BLOCK if n % INVERSE_BLOCK == 0 else BLOCK
    diag = inverse_diagonal_blocks(lower, width=base, transposed=transposed)

    if n == base:
        block = mx.contiguous(diag[0])
        if reverse:
            # ``_to_torch`` cannot export a negative-stride view, so the
            # reversed block has to be materialized.
            return mx.contiguous(block[::-1, ::-1])
        return block

    # Every node's split point depends only on its width, so the tree can be
    # enumerated up front and the narrow levels merged in ascending width
    # order: a node's children are always narrower, which is all the ordering
    # the depth-first walk was providing.
    levels = {}
    pending = [(0, n)]
    while pending:
        lo, hi = pending.pop()
        width = hi - lo
        if width <= base:
            continue
        half = (width // 2 + base - 1) // base * base
        levels.setdefault(width, []).append(lo)
        pending.append((lo, lo + half))
        pending.append((lo + half, hi))
    switch = max(BATCH_SWITCH, base)
    batched = sorted(width for width in levels if width <= switch)

    # ``blocks[width]`` stacks that width's finished inverses and ``slot``
    # names the stack entry that holds the inversion of the span at ``lo``.
    blocks = {base: diag}
    slot = {(base, lo): lo // base for lo in range(0, n, base)}
    for width in batched:
        spans = sorted(levels[width])
        half = (width // 2 + base - 1) // base * base
        tail = width - half
        if len(spans) == 1:
            # A single node has nothing to batch: issue its two GEMMs and its
            # assembly directly, which for the widest node also keeps each
            # full-width product on a launch of its own.
            lo = spans[0]
            lo2 = lo + half
            sub = mx.contiguous(lower[lo:lo + half, lo2:lo2 + tail].T) if transposed \
                else mx.contiguous(lower[lo2:lo2 + tail, lo:lo + half])
            corner = -fp32_gemm(
                fp32_gemm(blocks[tail][slot[(tail, lo2)]], sub),
                blocks[half][slot[(half, lo)]],
            )
            merged = _assemble_blocks(
                blocks[half][slot[(half, lo)]], corner, blocks[tail][slot[(tail, lo2)]],
                reverse=reverse and width == n,
            )
            del sub, corner
        else:
            # The sub-diagonal block already lives inside ``lower`` and each
            # operand stack is contiguous per batch, so a whole level reads in
            # place: gathering the blocks would undo the batching.
            if transposed:
                cross_at = [lo * n + lo + half for lo in spans]
            else:
                cross_at = [(lo + half) * n + lo for lo in spans]
            at_left = [slot[(half, lo)] * half * half for lo in spans]
            at_right = [slot[(tail, lo + half)] * tail * tail for lo in spans]
            batch = len(spans)
            scaled = _batched_gemm(
                blocks[tail],
                lower,
                _index(at_right),
                _index(cross_at),
                m=tail,
                n=half,
                k=tail,
                lda=tail,
                ldb=n,
                batch=batch,
                transpose_b=transposed,
            )
            corner = _batched_gemm(
                scaled,
                blocks[half],
                _index([entry * tail * half for entry in range(batch)]),
                _index(at_left),
                m=tail,
                n=half,
                k=half,
                lda=half,
                ldb=half,
                batch=batch,
                negate=True,
            )
            merged = _assemble_batched(
                blocks[half],
                corner,
                blocks[tail],
                _index(at_left),
                _index(at_right),
                h1=half,
                h2=tail,
                batch=batch,
            )
            del scaled, corner
        # The stacked form is uniform: one slot per node whether the level ran
        # batched or as a single node.
        blocks[width] = merged if len(spans) > 1 else merged[None]
        for entry, lo in enumerate(spans):
            slot[(width, lo)] = entry

    # The depth-first walk only ever reads the stacks that hold the inverses
    # of its own children, so every level below those would just keep the
    # bottom of the tree resident next to the result.
    needed = {n}
    for width in levels:
        if width > switch:
            half = (width // 2 + base - 1) // base * base
            needed.update((half, width - half))
    for width in [w for w in blocks if w != base and w not in needed]:
        del blocks[width]

    def recurse(lo: int, hi: int, *, root: bool = False):
        width = hi - lo
        if width <= switch:
            # A bottom level, already inverted by the batched pass -- including
            # the reversal, which the top level of a small factor folds into
            # its own assembly there.
            return mx.contiguous(blocks[width][slot[(width, lo)]])
        half = (width // 2 + base - 1) // base * base
        lo2 = lo + half
        left = recurse(lo, lo2)
        right = recurse(lo2, hi)
        if root and n >= ROOT_EVAL_MIN_DIM:
            # The inverse is one lazy graph, so every level below the root
            # stays resident until the final evaluation.  Retiring the two
            # halves here keeps the peak at one level of workspace for one sync.
            mx.eval(left, right)
        sub = mx.contiguous(lower[lo:lo + half, lo2:lo + width].T) if transposed \
            else mx.contiguous(lower[lo2:lo + width, lo:lo + half])
        corner = -fp32_gemm(fp32_gemm(right, sub), left)
        return _assemble_blocks(left, corner, right, reverse=root and reverse)

    return recurse(0, n, root=True)


# ---------------------------------------------------------------------------
# Torch bridge: the quantization pipeline is written against torch tensors.
# ---------------------------------------------------------------------------


def _to_mx(tensor):
    """Move a torch tensor to MLX.

    ``mx.array(mps_tensor)`` silently reads the wrong memory (it treats the
    buffer as host data), so the MPS path must go through DLPack.  The torch
    tensor must outlive the MLX array it feeds, which every caller here does.
    """

    import torch

    tensor = tensor.detach().float().contiguous()
    # The copy above is asynchronous on MPS and ``from_dlpack`` reads the raw
    # buffer, so the barrier has to come *after* it: synchronising first lets
    # MLX consume a half-written tensor (all zeros in practice).
    if tensor.device.type == "mps":
        torch.mps.synchronize()
    try:
        # Zero-copy: the DLPack capsule keeps ``tensor`` alive for as long as
        # MLX holds the view, and every caller keeps the source factor in
        # scope until the inverse has been evaluated.
        return mx.from_dlpack(tensor)
    except Exception:  # pragma: no cover - older MLX without DLPack consumers
        return mx.array(tensor.cpu().numpy())


def _to_torch(array, like):
    """Move an MLX array back to ``like``'s device and dtype."""

    import torch

    mx.eval(array)
    # Flush MLX's command queue before torch touches the same Metal device.
    mx.synchronize()
    return torch.from_dlpack(array).to(device=like.device, dtype=like.dtype)


def reversed_cholesky(H):
    """Return ``chol_lower(P @ H @ P)`` for the anti-diagonal permutation ``P``."""

    import torch

    # One two-axis flip, not two single-axis copies: at 8192 rows the pair
    # doubled the Hessian's footprint (268 MB) for the same permutation.
    return torch.linalg.cholesky(_staged(H).flip((0, 1)))


def reversed_cholesky_ex(H):
    """``cholesky_ex`` variant of :func:`reversed_cholesky` (never raises)."""

    import torch

    factor, info = torch.linalg.cholesky_ex(
        _staged(H).flip((0, 1)), check_errors=False
    )
    return factor, info


def _staged(H):
    """Move a host Hessian to MPS for the factorization.

    Apple silicon shares one memory pool between the CPU and the GPU, so this
    copy is a page-table update rather than a transfer, and the MPS Cholesky
    plus the Metal inverse together beat the CPU LAPACK chain by 5-12x above
    2048 rows.  The caller's tensor is left untouched and the factor is moved
    back by :func:`inverse_from_reversed_cholesky`.
    """

    if H.device.type != "cpu" or mx is None:
        return H
    import torch

    if not torch.backends.mps.is_available():
        return H
    return H.to("mps")


def inverse_from_reversed_cholesky(factor, like):
    """Finish ``chol_upper(H^-1)`` from ``chol_lower(P @ H @ P)``.

    ``like`` supplies the destination device and dtype.  ``factor`` must stay
    alive for the duration of the call: the MPS hand-off is zero-copy.
    """

    # ATen hands back the Cholesky factor as a transposed view, so ``factor.mT``
    # is the contiguous one and the hand-off copies nothing.  The kernels read
    # it transposed, which recovers the factor they invert.
    source = _to_mx(factor.mT)
    # Evaluate while ``factor`` still owns the buffer backing ``source``.
    mx.eval(source)
    # ``P @ X @ P`` is folded into the last assembly launch, so the result
    # arrives already reversed: a torch-side flip would be a second
    # full-size buffer on top of the one MLX just produced.
    inverse = inverse_lower(source, reverse=True, transposed=True)
    return _to_torch(inverse, like)


def metal_factor_supported(H, *, min_dim: int = MIN_METAL_DIM) -> bool:
    """Whether the Metal inverse-Cholesky path reproduces the torch result for ``H``.

    The reversal identity reads the mirrored triangle of ``H``, so it is only
    exactly equivalent for an exactly symmetric matrix; anything else falls
    back to the torch sequence rather than silently changing the factor.  A
    host (CPU) Hessian is accepted too: it is staged to MPS for the
    factorization and the factor is moved back, which is faster than the CPU
    LAPACK chain from :data:`MIN_HOST_METAL_DIM` rows up.
    """

    import torch

    if mx is None or H.device.type not in ("mps", "cpu"):
        return False
    if H.device.type == "cpu":
        if not torch.backends.mps.is_available():
            return False
        min_dim = max(min_dim, MIN_HOST_METAL_DIM)
    if H.dtype is not torch.float32 or H.dim() != 2 or H.shape[0] != H.shape[1]:
        return False
    if H.shape[0] < min_dim:
        return False
    from ..utils.env import env_flag

    if env_flag(DISABLE_ENV, "0"):
        return False
    return bool(torch.equal(H, H.mT))


def _pad_to_block(H):
    """Embed ``H`` in a ``BLOCK``-aligned matrix with an identity tail."""

    import torch

    n = H.shape[0]
    pad = (-n) % BLOCK
    if pad == 0:
        return H, n
    padded = torch.zeros((n + pad, n + pad), dtype=H.dtype, device=H.device)
    padded[:n, :n] = H
    tail = torch.arange(n, n + pad, device=H.device)
    padded[tail, tail] = 1.0
    return padded, n


def inverse_cholesky_factor(H):
    """Return the GPT-QModel Hessian factor ``U`` with ``U^T U = H^-1``.

    ``U`` is upper triangular and equals the classic
    ``cholesky(cholesky_inverse(cholesky(H)), upper=True)`` result, computed
    with a single Cholesky plus a Metal triangular inverse.  ``H`` must be
    symmetric positive definite FP32; the caller keeps ownership of ``H``.
    """

    import math

    import torch
    padded, n = _pad_to_block(H)
    factor = reversed_cholesky(padded)
    result = inverse_from_reversed_cholesky(factor, H)[:n, :n]
    # ``aminmax`` propagates NaN and inf, so two scalars replace the n**2-byte
    # bool mask that ``isfinite`` would materialise just to reduce it.
    low, high = result.aminmax()
    if not (math.isfinite(low.item()) and math.isfinite(high.item())):
        # ``cholesky_inverse`` raises on a singular factor; the Metal kernel
        # propagates inf/nan, so keep the failure mode identical for callers
        # that use it to drive a damp retry.
        raise torch._C._LinAlgError("non-finite inverse Cholesky factor")
    return result


__all__ = [
    "BLOCK",
    "DISABLE_ENV",
    "INVERSE_BLOCK",
    "MIN_METAL_DIM",
    "MIN_HOST_METAL_DIM",
    "BATCH_SWITCH",
    "ROOT_EVAL_MIN_DIM",
    "fp32_gemm",
    "inverse_cholesky_factor",
    "inverse_diagonal_blocks",
    "inverse_from_reversed_cholesky",
    "inverse_lower",
    "metal_factor_supported",
    "reversed_cholesky",
    "reversed_cholesky_ex",
]
