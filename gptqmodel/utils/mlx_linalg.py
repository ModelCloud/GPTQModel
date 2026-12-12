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

The Metal kernels and the recursive triangular inverse now live in
``gptqmodel_torch.linalg``.  This module is the ``gptqmodel``-facing
compatibility layer: it re-exports the shared GEMM primitives and keeps the
recursion and Hessian-factor orchestration local because their constants and
padding/error behaviour are part of this module's API.
"""

from __future__ import annotations

from functools import lru_cache


try:  # CPU-only hosts must still be able to import the quantization pipeline.
    import mlx.core as mx
except ImportError:  # pragma: no cover - non-Apple installs
    mx = None


# The GEMM, batched-assembly and diagonal-block-inverse primitives are shared
# with the standalone ``gptqmodel_torch`` distribution.  Only the recursion and
# the Hessian-factor orchestration stay here: their constants are patched by
# the tests and their padding/error behaviour is part of this module's API.
#
# The import is optional: a CUDA/ROCm/NPU host imports this module from
# ``gptq.py`` but never calls the Metal primitives (``mx`` is ``None`` and
# ``metal_factor_supported`` returns ``False``), so a missing or older
# standalone package must not break the quantization import.
try:
    from gptqmodel_torch.linalg import gemm as _gemm
    from gptqmodel_torch.linalg.gemm import (
        BLOCK,
        INVERSE_BLOCK,
        _assemble_batched,
        _assemble_blocks,
        _batched_gemm,
        _index,
        fp32_gemm,
        inverse_diagonal_blocks,
    )
except ImportError:  # pragma: no cover - non-Apple host without the package
    _gemm = None
    BLOCK = 32
    INVERSE_BLOCK = 64

    def _shared_gemm_unavailable(*args, **kwargs):
        raise RuntimeError(
            "the Metal linalg primitives need a gptqmodel-torch build that "
            "ships gptqmodel_torch.linalg.gemm"
        )

    _assemble_batched = _assemble_blocks = _batched_gemm = _index = _shared_gemm_unavailable
    fp32_gemm = inverse_diagonal_blocks = _shared_gemm_unavailable


#: Smallest Hessian side length where the Metal path beats the torch MPS chain.
MIN_METAL_DIM = 1024

#: Smallest host Hessian staged to MPS.  Measured end to end through
#: ``recover_damped_hessian_factor`` on an M5 Ultra: 768 rows 1.03-1.15x (the
#: 0.5 ms staging hand-off costs about what the shorter LAPACK chain saves),
#: 1024 1.67x, 2048 4.55x, 4096 7.28x.  The floor is 768 because that is the
#: Qwen3-MoE expert width: it stays above 1.0x and keeps the expert Hessians
#: on the native kernels instead of LAPACK.
MIN_HOST_METAL_DIM = 768

#: Env switch to force the pure-torch sequence (``1`` disables the Metal path).
DISABLE_ENV = "GPTQMODEL_DISABLE_MLX_LINALG"

# ``BLOCK`` and ``INVERSE_BLOCK`` are imported from the shared GEMM module.  The
# recursion below reads these module-level names, so patching them here (as the
# tests do) still changes the base case exactly as it did before.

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


# The launch-count test clears these caches between runs.  The kernels now live
# in ``gptqmodel_torch.linalg.gemm``; these wrappers preserve the historical
# private names (and their ``cache_clear`` hook) without duplicating the Metal
# source in this compatibility module.
@lru_cache(maxsize=1)
def _gemm_kernel():
    return _gemm._gemm_kernel()


@lru_cache(maxsize=1)
def _batched_gemm_kernel():
    return _gemm._batched_gemm_kernel()


@lru_cache(maxsize=1)
def _batched_assemble_kernel():
    return _gemm._batched_assemble_kernel()


@lru_cache(maxsize=1)
def _block_inverse_kernel():
    return _gemm._block_inverse_kernel()


@lru_cache(maxsize=1)
def _assemble_kernel():
    return _gemm._assemble_kernel()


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
    if tensor.device.type == "cpu":
        # Owned copy: DLPack of a host tensor would leave MLX aliasing torch's
        # buffer, and the two allocators corrupt one another on free.
        return mx.array(tensor)
    # The copy above is asynchronous on MPS and ``from_dlpack`` reads the raw
    # buffer, so the barrier has to come *after* it: synchronising first lets
    # MLX consume a half-written tensor (all zeros in practice).
    if tensor.device.type == "mps":
        torch.mps.synchronize()
    # Zero-copy: the DLPack capsule keeps ``tensor`` alive for as long as MLX
    # holds the view, and every caller keeps the source factor in scope until
    # the inverse has been evaluated.
    return mx.from_dlpack(tensor)


def _to_torch(array, like):
    """Copy an MLX array back to ``like``'s device and dtype."""

    from gptqmodel_torch.linalg._bridge import array_to_torch

    return array_to_torch(array, device=like.device, dtype=like.dtype)


def _native_cholesky():
    """Return the JIT Cholesky module, or ``None`` when it is unavailable."""

    try:
        # The package re-exports the ``cholesky`` *function*, which shadows the
        # submodule attribute, so import the module by name.
        from importlib import import_module

        module = import_module("gptqmodel_torch.linalg.cholesky")
    except ImportError:  # pragma: no cover - non-Apple host without the package
        return None
    return module


def _cholesky_lower(matrix):
    """``torch.linalg.cholesky`` through the JIT kernel when it covers ``matrix``."""

    import torch

    module = _native_cholesky()
    if module is not None and module.cholesky_supported(matrix):
        try:
            return module.cholesky(matrix)
        except (RuntimeError, ValueError):
            pass
    return torch.linalg.cholesky(matrix)


def _cholesky_lower_ex(matrix):
    """``torch.linalg.cholesky_ex`` through the JIT kernel when it applies."""

    import torch

    module = _native_cholesky()
    if module is not None and module.cholesky_supported(matrix):
        try:
            # ``cholesky`` probes with a min/max pair instead of the exact
            # leading-minor index, so the success path is ~0.2 ms cheaper at
            # 768 rows. The index is only needed when the probe fails.
            factor = module.cholesky(matrix)
            info = torch.zeros((), dtype=torch.int32, device=matrix.device)
            return factor, info
        except torch.linalg.LinAlgError:
            try:
                return module.cholesky_ex(matrix, check_errors=False)
            except (RuntimeError, ValueError):
                pass
        except (RuntimeError, ValueError):
            pass
    return torch.linalg.cholesky_ex(matrix, check_errors=False)


def reversed_cholesky(H):
    """Return ``chol_lower(P @ H @ P)`` for the anti-diagonal permutation ``P``."""

    # One two-axis flip, not two single-axis copies: at 8192 rows the pair
    # doubled the Hessian's footprint (268 MB) for the same permutation.
    return _cholesky_lower(_staged(H).flip((0, 1)))


def reversed_cholesky_ex(H):
    """``cholesky_ex`` variant of :func:`reversed_cholesky` (never raises)."""

    return _cholesky_lower_ex(_staged(H).flip((0, 1)))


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


def metal_factor_supported(H, *, min_dim: int | None = None) -> bool:
    """Whether the Metal inverse-Cholesky path reproduces the torch result for ``H``.

    The reversal identity reads the mirrored triangle of ``H``, so it is only
    exactly equivalent for an exactly symmetric matrix; anything else falls
    back to the torch sequence rather than silently changing the factor.  A
    host (CPU) Hessian is accepted too: it is staged to MPS for the
    factorization and the factor is moved back, which is faster than the CPU
    LAPACK chain from :data:`MIN_HOST_METAL_DIM` rows up.  The triangular
    inverse needs a side length that is a multiple of :data:`BLOCK`; an
    unaligned matrix must stay on torch instead of raising from the kernel.

    ``min_dim`` overrides the device floor; by default a Metal operand uses
    :data:`MIN_METAL_DIM` and a host operand uses :data:`MIN_HOST_METAL_DIM`.
    """

    import torch

    if mx is None or H.device.type not in ("mps", "cpu"):
        return False
    if H.device.type == "cpu":
        if not torch.backends.mps.is_available():
            return False
        floor = MIN_HOST_METAL_DIM if min_dim is None else min_dim
    else:
        floor = MIN_METAL_DIM if min_dim is None else min_dim
    if H.dtype is not torch.float32 or H.dim() != 2 or H.shape[0] != H.shape[1]:
        return False
    if H.shape[0] < floor:
        return False
    if H.shape[0] % BLOCK:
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
