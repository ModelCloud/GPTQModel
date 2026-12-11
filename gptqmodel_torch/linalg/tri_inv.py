# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Divide-and-conquer inverse of a lower-triangular FP32 factor on Metal.

Ported from ``gptqmodel.utils.mlx_linalg``. The identity

    ``[[A, 0], [B, C]]^-1 = [[A^-1, 0], [-C^-1 B A^-1, C^-1]]``

turns the inverse into a recursion of exact-FP32 GEMMs, so the result matches
the torch triangular solve to FP32 rounding rather than trading precision for
speed. ``inverse_lower`` is the primitive used by the Hessian inverse-Cholesky
path; it is exposed on its own because several quantizers solve the same
triangular system.
"""

from __future__ import annotations

from ._bridge import mx
from .gemm import (
    BLOCK,
    _assemble_batched,
    _assemble_blocks,
    _batched_gemm,
    _index,
    fp32_gemm,
    inverse_diagonal_blocks,
)


#: Smallest factor where retiring the recursion's sub-levels early pays.
ROOT_EVAL_MIN_DIM = 4096

#: Width of the diagonal blocks inverted by the base case.  The block-inverse
#: kernel needs a ``B x (B+1)`` threadgroup buffer, so 32 keeps two warps'
#: worth of work per launch while leaving the 64-wide shared-memory budget for
#: the GEMMs.  At 2048 rows this measured faster than the 64-wide base because
#: the extra level is batched and the narrower inverse kernel is cheaper.
BASE_BLOCK = 32

#: Widest level merged into batched launches.  Merging through 1024 rows keeps
#: the whole tree to a handful of batched levels; batching the 2048-row root
#: instead costs a full-size ``contiguous`` copy on the way out.
BATCH_SWITCH = 1024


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
    base = BASE_BLOCK if n % BASE_BLOCK == 0 else BLOCK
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
