# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FP32 inference from NF12 weights for routers and score projections.

The upstream NF12 MMA operator accepts BF16 activations and returns BF16. A
router needs its checkpoint's BF16 weight but keeps FP32 activations, reduction,
and scores. This kernel decodes each weight fragment in registers and performs
FP32 multiply-accumulate without materializing a dense weight matrix.
"""

from __future__ import annotations

import threading
import weakref

import torch
import torch.nn.functional as F


try:
    import triton
    import triton.language as tl
except ImportError:  # no Triton (e.g. macOS): the module still imports for the pure-torch paths
    triton = None
    tl = None

from .api import NF12Weight


# The multi-row gate kernel below is written in Gluon so the accumulator layout
# (and therefore the reduction tree) is pinned rather than inferred; plain
# ``tl`` picks warpsPerCTA [2, 2] for a [2, 1024] tile and changes the bits.
try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
except ImportError:  # pragma: no cover - Triton builds without Gluon
    gluon = None
    gl = None


def _gluon_jit(fn=None, **options):
    """Apply ``gluon.jit`` when available; callers check ``gate_rows_error()``.

    Keyword options such as ``do_not_specialize`` are forwarded to ``gluon.jit``.
    """
    if fn is None:
        return lambda inner: _gluon_jit(inner, **options)
    return fn if gluon is None else gluon.jit(fn, **options)


def _jit(fn=None, **options):
    """``triton.jit`` when Triton is available; identity otherwise so import succeeds.

    The decorated bodies only need ``tl`` when a launcher runs them, and every
    launcher calls :func:`_require_triton` first. Keyword options such as
    ``do_not_specialize`` are forwarded to ``triton.jit``.
    """
    if fn is None:
        return lambda inner: _jit(inner, **options)
    return triton.jit(fn, **options) if triton is not None else fn


def _require_triton() -> None:
    if triton is None:
        raise RuntimeError("nf12: the FP32 gate kernels need Triton, which this build does not have")


_gate_views: weakref.WeakKeyDictionary[NF12Weight, tuple[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = (
    weakref.WeakKeyDictionary()
)
_gate_lock = threading.Lock()


def _gate_cache_key(weight: NF12Weight) -> tuple:
    """Track source replacement, ordinary in-place writes, and exponent edits."""

    def tensor_key(tensor: torch.Tensor) -> tuple:
        try:
            version = None if tensor.is_inference() else tensor._version
        except RuntimeError:
            version = None
        return (id(tensor), tensor.data_ptr(), tensor.device, tensor.dtype,
                tuple(tensor.shape), version)

    return tensor_key(weight.packed), tensor_key(weight.escapes), weight.exp_base


def prepare_fp32_gate(weight: NF12Weight) -> None:
    """Prepare compressed K-contiguous planes for 128/384x5120 B1 routers.

    This is a load-time operation. The temporary BF16 decode dies before
    inference; the weakly owned cache retains only 12-bit packed planes and
    escaped BF16 groups. The ordinary tiled NF12 layout remains available for
    all other projection geometries.
    """
    n, k = weight.shape
    if n not in (128, 384) or k != 5120 or weight.device.type != "cuda":
        raise ValueError("prepare_fp32_gate requires a CUDA NF12 [128 or 384,5120] weight")
    with _gate_lock:
        key = _gate_cache_key(weight)
        # An explicit prepare always rebuilds. Neither inference tensors nor
        # writes through ``.data`` have a usable version counter, so callers
        # can reprepare after those edits without relying on a separate clear.
        # A stale view must not survive if rebuilding fails.
        _gate_views.pop(weight, None)
        dense = weight.decode()
        bits = (dense.view(torch.int16).to(torch.int32) & 65535).view(n, 640, 8)
        exponent = (bits >> 7) & 255
        sign = bits >> 15
        offset = (exponent - 2 * weight.exp_base) >> 1
        meta_bytes = ((sign[:, :, 0::2] << 7) | offset[:, :, 0::2] |
                      (sign[:, :, 1::2] << 6) | (offset[:, :, 1::2] << 3))
        meta = (meta_bytes[:, :, 0] | (meta_bytes[:, :, 1] << 8) |
                (meta_bytes[:, :, 2] << 16) | (meta_bytes[:, :, 3] << 24)).contiguous()
        low = (bits & 255).to(torch.uint8).view(n, 5120).contiguous()
        valid = (((exponent >= 2 * weight.exp_base) &
                  (exponent <= 2 * weight.exp_base + 15)).all(-1) & (meta != 0))
        escaped_groups = ~valid
        escapes = bits[escaped_groups].to(torch.int16).contiguous()
        escaped_count = escapes.shape[0]
        if escaped_count:
            low_words = low.view(torch.int32).view(n, 640, 2)
            low_words[:, :, 0][escaped_groups] = torch.arange(
                escaped_count, dtype=torch.int32, device=weight.device)
            low_words[:, :, 1][escaped_groups] = 0
            meta[escaped_groups] = 0
        del dense, bits, exponent, sign, offset, meta_bytes, valid, escaped_groups
        if _gate_cache_key(weight) != key:
            raise RuntimeError("NF12 weight changed while preparing the FP32 gate view")
        _gate_views[weight] = (key, (meta, low, escapes))


def _get_gate_view(weight: NF12Weight):
    with _gate_lock:
        cached = _gate_views.get(weight)
        if cached is None:
            return None
        if cached[0] != _gate_cache_key(weight):
            _gate_views.pop(weight, None)
            return None
        return cached[1]


@_jit
def cutlass_linear_fp32_gate_planes(
    x_ptr, meta_ptr, low_ptr, escapes_ptr, bias_ptr, out_ptr,
    n: tl.constexpr, exp_base: tl.constexpr, has_bias: tl.constexpr, m: tl.constexpr,
    block_k: tl.constexpr,
):
    """One router row per CTA; share its packed decode across six inputs."""
    output_row = tl.program_id(0)
    cols = tl.arange(0, block_k)
    acc0 = tl.full((block_k,), 0, tl.float32)
    if m == 6:
        acc1 = tl.full((block_k,), 0, tl.float32)
        acc2 = tl.full((block_k,), 0, tl.float32)
        acc3 = tl.full((block_k,), 0, tl.float32)
        acc4 = tl.full((block_k,), 0, tl.float32)
        acc5 = tl.full((block_k,), 0, tl.float32)
    low_u32 = low_ptr.to(tl.pointer_type(tl.uint32))

    for block in range(tl.cdiv(5120, block_k)):
        col = block * block_k + cols
        valid = col < 5120
        meta = tl.load(meta_ptr + output_row * 640 + col // 8, valid, other=0).to(tl.uint32)
        low = tl.load(low_ptr + output_row * 5120 + col, valid, other=0).to(tl.uint32)
        slot = col % 8
        meta_byte = (meta >> (8 * (slot // 2))) & 255
        high_even = (meta_byte & 0x87) + exp_base
        high_odd = (((meta_byte << 1) & 0x80) | ((meta_byte >> 3) & 7)) + exp_base
        high = tl.where(slot % 2 == 0, high_even, high_odd)
        index = tl.load(low_u32 + (output_row * 5120 + (col // 8) * 8) // 4,
                        valid & (meta == 0), other=0)
        escaped = tl.load(escapes_ptr + index * 8 + slot, valid & (meta == 0),
                          other=0).to(tl.uint16, bitcast=True)
        bits = tl.where(meta == 0, escaped.to(tl.uint32), (high << 8) | low)
        w = (bits << 16).to(tl.float32, bitcast=True)
        x0 = tl.load(x_ptr + col, valid, other=0)
        acc0 = tl.fma(x0, w, acc0)
        if m == 6:
            x1 = tl.load(x_ptr + 5120 + col, valid, other=0)
            x2 = tl.load(x_ptr + 10240 + col, valid, other=0)
            x3 = tl.load(x_ptr + 15360 + col, valid, other=0)
            x4 = tl.load(x_ptr + 20480 + col, valid, other=0)
            x5 = tl.load(x_ptr + 25600 + col, valid, other=0)
            acc1 = tl.fma(x1, w, acc1)
            acc2 = tl.fma(x2, w, acc2)
            acc3 = tl.fma(x3, w, acc3)
            acc4 = tl.fma(x4, w, acc4)
            acc5 = tl.fma(x5, w, acc5)

    bias = tl.load(bias_ptr + output_row) if has_bias else 0.0
    tl.store(out_ptr + output_row, tl.sum(acc0, 0) + bias)
    if m == 6:
        tl.store(out_ptr + n + output_row, tl.sum(acc1, 0) + bias)
        tl.store(out_ptr + 2 * n + output_row, tl.sum(acc2, 0) + bias)
        tl.store(out_ptr + 3 * n + output_row, tl.sum(acc3, 0) + bias)
        tl.store(out_ptr + 4 * n + output_row, tl.sum(acc4, 0) + bias)
        tl.store(out_ptr + 5 * n + output_row, tl.sum(acc5, 0) + bias)


@_gluon_jit
def cutlass_gate_rows_x(ptr, row, m, full_tiles: gl.constexpr):
    # When full_tiles, every row of every tile exists: skip the mask and its
    # zero-fill. The loaded values (and therefore the bits) are the same.
    if full_tiles:
        return gl.load(ptr)
    else:
        return gl.load(ptr, mask=row < m, other=0)


@_gluon_jit
def cutlass_gate_rows_step(
    x_row, meta_ptr, low_ptr, low_u32, escapes_ptr, gate, cols, block,
    acc0, acc1, acc2, acc3, acc4, acc5,
    m, base_m, exp_base: gl.constexpr, rows_m: gl.constexpr,
    full_tiles: gl.constexpr, block_k: gl.constexpr,
):
    col = block * block_k + cols
    col2 = gl.expand_dims(col, 0)
    gate2 = gl.expand_dims(gate, 1)
    meta = gl.load(meta_ptr + gate2 * 640 + col2 // 8).to(gl.uint32)
    low = gl.load(low_ptr + gate2 * 5120 + col2).to(gl.uint32)
    slot = col2 % 8
    meta_byte = (meta >> (8 * (slot // 2))) & 255
    high_even = (meta_byte & 0x87) + exp_base
    high_odd = (((meta_byte << 1) & 0x80) | ((meta_byte >> 3) & 7)) + exp_base
    high = gl.where(slot % 2 == 0, high_even, high_odd)
    # A zero meta word is an escaped group; its first low word is the index.
    escape = meta == 0
    index = gl.load(low_u32 + (gate2 * 5120 + (col2 // 8) * 8) // 4, escape, other=0)
    escaped = gl.load(escapes_ptr + index * 8 + slot, escape, other=0).to(gl.uint16, bitcast=True)
    bits = gl.where(escape, escaped.to(gl.uint32), (high << 8) | low)
    w = (bits << 16).to(gl.float32, bitcast=True)
    x0 = cutlass_gate_rows_x(x_row + col, base_m, m, full_tiles)
    acc0 = gl.fma(gl.expand_dims(x0, 0), w, acc0)
    if rows_m > 1:
        x1 = cutlass_gate_rows_x(x_row + 5120 + col, base_m + 1, m, full_tiles)
        acc1 = gl.fma(gl.expand_dims(x1, 0), w, acc1)
    if rows_m > 2:
        x2 = cutlass_gate_rows_x(x_row + 10240 + col, base_m + 2, m, full_tiles)
        acc2 = gl.fma(gl.expand_dims(x2, 0), w, acc2)
    if rows_m > 3:
        x3 = cutlass_gate_rows_x(x_row + 15360 + col, base_m + 3, m, full_tiles)
        acc3 = gl.fma(gl.expand_dims(x3, 0), w, acc3)
    if rows_m > 4:
        x4 = cutlass_gate_rows_x(x_row + 20480 + col, base_m + 4, m, full_tiles)
        acc4 = gl.fma(gl.expand_dims(x4, 0), w, acc4)
    if rows_m > 5:
        x5 = cutlass_gate_rows_x(x_row + 25600 + col, base_m + 5, m, full_tiles)
        acc5 = gl.fma(gl.expand_dims(x5, 0), w, acc5)
    return acc0, acc1, acc2, acc3, acc4, acc5


@_gluon_jit(do_not_specialize=["m"])
def cutlass_linear_fp32_gate_planes_rows(
    x_ptr, meta_ptr, low_ptr, escapes_ptr, bias_ptr, out_ptr,
    m, n: gl.constexpr, exp_base: gl.constexpr, has_bias: gl.constexpr,
    rows_n: gl.constexpr, rows_m: gl.constexpr, unroll: gl.constexpr,
    full_tiles: gl.constexpr,
):
    """B1 plane-kernel arithmetic for ``rows_n`` gate rows x ``rows_m`` inputs per CTA.

    Shapes: ``x`` contiguous FP32 ``[m, 5120]``; ``meta``/``low``/``escapes``
    the prepared K-contiguous gate view of an ``[n, 5120]`` weight
    (``prepare_fp32_gate``); ``out`` contiguous FP32 ``[m, n]``. Grid
    ``(n // rows_n, cdiv(m, rows_m))``, ``num_warps=4``.

    ``cutlass_linear_fp32_gate_planes`` gives every CTA one gate row and re-reads all
    activation rows per CTA, so an M=6 call moves 384 x 120 KiB of activations
    through L2/L1 for 2.9 MB of packed weight. Here one CTA decodes ``rows_n``
    gate rows per K step and applies them to ``rows_m`` activation rows held in
    registers, dividing that traffic by ``rows_n``.

    Arithmetic contract (bit-identical to ``cutlass_linear_fp32_gate_planes`` per
    output, for every ``m``, ``rows_n``, ``rows_m`` and ``unroll``): the
    accumulator is ``[rows_n, 1024]`` in BlockedLayout([1, 8], [1, 32],
    [1, 4]), i.e. each gate row's lane axis has exactly the 1-D plane kernel's
    layout (8 contiguous lanes per thread, 32 threads, 4 warps). Each lane is
    a 5-step FP32 FMA chain in ascending K order, then ``gl.sum`` along the
    lane axis performs the same in-thread fold, warp butterfly (16..1) and
    4-warp combine. Rows are independent; ``m`` only masks activation loads
    and output stores, so any row count reproduces the B1 bits of each row.

    ``m`` is a runtime argument that Triton does not specialize (no ``== 1``
    or divisibility variants). ``full_tiles`` is the single compile-time mask
    decision, ``m % rows_m == 0``, so one geometry has at most two variants.
    As a constexpr, ``m`` compiled one variant per distinct batch width and
    grew the kernel cache without bound.
    """
    block_k: gl.constexpr = 1024
    tile: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [1, 4], [1, 0])
    gl.static_assert(gl.num_warps() == 4, "the B1 reduction tree is defined for 4 warps")
    gl.static_assert(rows_m >= 1 and rows_m <= 6, "rows_m must be 1..6")
    gl.static_assert(n % rows_n == 0, "rows_n must divide n")
    gate = gl.program_id(0) * rows_n + gl.arange(0, rows_n, layout=gl.SliceLayout(1, tile))
    base_m = gl.program_id(1) * rows_m
    cols = gl.arange(0, block_k, layout=gl.SliceLayout(0, tile))
    acc0 = gl.full((rows_n, block_k), 0, gl.float32, tile)
    acc1 = gl.full((rows_n, block_k), 0, gl.float32, tile)
    acc2 = gl.full((rows_n, block_k), 0, gl.float32, tile)
    acc3 = gl.full((rows_n, block_k), 0, gl.float32, tile)
    acc4 = gl.full((rows_n, block_k), 0, gl.float32, tile)
    acc5 = gl.full((rows_n, block_k), 0, gl.float32, tile)
    low_u32 = low_ptr.to(gl.pointer_type(gl.uint32))
    x_row = x_ptr + base_m * 5120
    if unroll:
        for block in gl.static_range(5120 // block_k):
            acc0, acc1, acc2, acc3, acc4, acc5 = cutlass_gate_rows_step(
                x_row, meta_ptr, low_ptr, low_u32, escapes_ptr, gate, cols, block,
                acc0, acc1, acc2, acc3, acc4, acc5, m, base_m, exp_base, rows_m,
                full_tiles, block_k)
    else:
        for block in range(5120 // block_k):
            acc0, acc1, acc2, acc3, acc4, acc5 = cutlass_gate_rows_step(
                x_row, meta_ptr, low_ptr, low_u32, escapes_ptr, gate, cols, block,
                acc0, acc1, acc2, acc3, acc4, acc5, m, base_m, exp_base, rows_m,
                full_tiles, block_k)
    if has_bias:
        bias = gl.load(bias_ptr + gate)
    else:
        bias = 0.0
    out_row = out_ptr + base_m * n + gate
    gl.store(out_row, gl.sum(acc0, 1) + bias, mask=base_m < m)
    if rows_m > 1:
        gl.store(out_row + n, gl.sum(acc1, 1) + bias, mask=base_m + 1 < m)
    if rows_m > 2:
        gl.store(out_row + 2 * n, gl.sum(acc2, 1) + bias, mask=base_m + 2 < m)
    if rows_m > 3:
        gl.store(out_row + 3 * n, gl.sum(acc3, 1) + bias, mask=base_m + 3 < m)
    if rows_m > 4:
        gl.store(out_row + 4 * n, gl.sum(acc4, 1) + bias, mask=base_m + 4 < m)
    if rows_m > 5:
        gl.store(out_row + 5 * n, gl.sum(acc5, 1) + bias, mask=base_m + 5 < m)


@_jit(do_not_specialize=["m"])
def cutlass_linear_fp32(
    x_ptr, packed_ptr, escapes_ptr, bias_ptr, rows_ptr, out_ptr,
    n: tl.constexpr, output_n: tl.constexpr, k: tl.constexpr, m,
    exp_base: tl.constexpr, block_m: tl.constexpr, block_k: tl.constexpr,
    has_bias: tl.constexpr, indexed: tl.constexpr,
):
    """One packed-output-row CTA per activation tile for any row count ``m``.

    Shapes: ``x`` contiguous FP32 ``[m, k]``; ``packed``/``escapes`` the NF12
    weight storage; ``rows`` an optional output-row map; ``out`` contiguous
    FP32 ``[m, output_n]``. Grid ``(output_n, cdiv(m, block_m))``.

    ``m`` is a runtime argument that Triton does not specialize (no ``== 1``
    or divisibility variants): it only masks activation loads and output
    stores, never the K loop, tile shape or accumulation order. As a
    ``tl.constexpr`` it compiled one variant per distinct batch width. The
    launcher buckets ``block_m`` to ``min(next_pow2(m), 8)``, so the mask
    geometry stays compile-time and a router geometry has at most four
    variants instead of up to 254.
    """
    output_row = tl.program_id(0)
    # Compare before narrowing: an out-of-range int64 ID can otherwise wrap
    # into a valid int32 row and read the wrong packed weight.
    row_id = tl.load(rows_ptr + output_row) if indexed else output_row
    valid_row = (row_id >= 0) & (row_id < n)
    row_n = row_id.to(tl.int32)
    row_m = tl.program_id(1) * block_m + tl.arange(0, block_m)
    cols = tl.arange(0, block_k)
    accum = tl.full((block_m, block_k), 0, tl.float32)
    packed_u32 = packed_ptr.to(tl.pointer_type(tl.uint32))

    for block in range(tl.cdiv(k, block_k)):
        col = block * block_k + cols
        valid = (col < k) & valid_row
        # One 16x64 super-atom has 1,536 bytes. Its three 512-byte planes
        # hold a meta word and two low-byte words per lane and 16-column atom.
        super_atom = ((row_n // 16) * (k // 64) + col // 64) * 1536
        atom = (col % 64) // 16
        lane = (row_n % 8) * 4 + ((col % 16) % 8) // 2
        slot = ((row_n % 16) // 8) * 2 + ((col % 16) // 8) * 4 + col % 2
        meta_offset = super_atom + 16 * lane + 4 * atom
        low_offset = (super_atom + tl.where(atom < 2, 512, 1024)
                      + 16 * lane + 8 * (atom % 2))
        meta = tl.load(packed_u32 + meta_offset // 4, valid, other=0)
        low0 = tl.load(packed_u32 + low_offset // 4, valid, other=0)
        low1 = tl.load(packed_u32 + low_offset // 4 + 1, valid, other=0)
        low = tl.where(slot < 4, low0 >> (8 * slot), low1 >> (8 * (slot - 4))) & 255
        meta_byte = (meta >> (8 * (slot // 2))) & 255
        high_even = (meta_byte & 0x87) + exp_base
        high_odd = (((meta_byte << 1) & 0x80) | ((meta_byte >> 3) & 0x07)) + exp_base
        high = tl.where(slot % 2 == 0, high_even, high_odd)
        ordinary = (high << 8) | low
        # A zero meta word is an escaped group; low0 is its table index.
        escaped = tl.load(escapes_ptr + low0 * 8 + slot,
                          valid & (meta == 0), other=0).to(tl.uint16, bitcast=True)
        bits = tl.where(meta == 0, escaped.to(tl.uint32), ordinary)
        weight = (bits << 16).to(tl.float32, bitcast=True)
        activation = tl.load(x_ptr + row_m[:, None] * k + col[None, :],
                             (row_m[:, None] < m) & valid[None, :], other=0)
        accum = tl.fma(activation, weight[None, :], accum)

    result = tl.sum(accum, axis=1)
    if has_bias:
        result += tl.load(bias_ptr + row_n, valid_row, other=0)
    tl.store(out_ptr + row_m * output_n + output_row, result, row_m < m)


@_jit
def cutlass_linear_fp32_six_b1(
    x_ptr, packed_ptr, escapes_ptr, bias_ptr, out_ptr,
    n: tl.constexpr, k: tl.constexpr, exp_base: tl.constexpr,
    has_bias: tl.constexpr,
):
    """One weight decode and six independent ordinary-B1 reduction trees."""
    output_row = tl.program_id(0)
    row = tl.arange(0, 1)
    cols = tl.arange(0, 256)
    acc0 = tl.full((1, 256), 0, tl.float32)
    acc1 = tl.full((1, 256), 0, tl.float32)
    acc2 = tl.full((1, 256), 0, tl.float32)
    acc3 = tl.full((1, 256), 0, tl.float32)
    acc4 = tl.full((1, 256), 0, tl.float32)
    acc5 = tl.full((1, 256), 0, tl.float32)
    packed_u32 = packed_ptr.to(tl.pointer_type(tl.uint32))

    for block in range(tl.cdiv(k, 256)):
        col = block * 256 + cols
        valid = col < k
        super_atom = ((output_row // 16) * (k // 64) + col // 64) * 1536
        atom = (col % 64) // 16
        lane = (output_row % 8) * 4 + ((col % 16) % 8) // 2
        slot = ((output_row % 16) // 8) * 2 + ((col % 16) // 8) * 4 + col % 2
        meta_offset = super_atom + 16 * lane + 4 * atom
        low_offset = (super_atom + tl.where(atom < 2, 512, 1024)
                      + 16 * lane + 8 * (atom % 2))
        meta = tl.load(packed_u32 + meta_offset // 4, valid, other=0)
        low0 = tl.load(packed_u32 + low_offset // 4, valid, other=0)
        low1 = tl.load(packed_u32 + low_offset // 4 + 1, valid, other=0)
        low = tl.where(slot < 4, low0 >> (8 * slot), low1 >> (8 * (slot - 4))) & 255
        meta_byte = (meta >> (8 * (slot // 2))) & 255
        high_even = (meta_byte & 0x87) + exp_base
        high_odd = (((meta_byte << 1) & 0x80) | ((meta_byte >> 3) & 0x07)) + exp_base
        high = tl.where(slot % 2 == 0, high_even, high_odd)
        ordinary = (high << 8) | low
        escaped = tl.load(escapes_ptr + low0 * 8 + slot,
                          valid & (meta == 0), other=0).to(tl.uint16, bitcast=True)
        bits = tl.where(meta == 0, escaped.to(tl.uint32), ordinary)
        weight = (bits << 16).to(tl.float32, bitcast=True)[None, :]
        x0 = tl.load(x_ptr + row[:, None] * k + col[None, :], valid[None, :], other=0)
        x1 = tl.load(x_ptr + (row[:, None] + 1) * k + col[None, :], valid[None, :], other=0)
        x2 = tl.load(x_ptr + (row[:, None] + 2) * k + col[None, :], valid[None, :], other=0)
        x3 = tl.load(x_ptr + (row[:, None] + 3) * k + col[None, :], valid[None, :], other=0)
        x4 = tl.load(x_ptr + (row[:, None] + 4) * k + col[None, :], valid[None, :], other=0)
        x5 = tl.load(x_ptr + (row[:, None] + 5) * k + col[None, :], valid[None, :], other=0)
        acc0 = tl.fma(x0, weight, acc0)
        acc1 = tl.fma(x1, weight, acc1)
        acc2 = tl.fma(x2, weight, acc2)
        acc3 = tl.fma(x3, weight, acc3)
        acc4 = tl.fma(x4, weight, acc4)
        acc5 = tl.fma(x5, weight, acc5)

    bias = tl.load(bias_ptr + output_row) if has_bias else 0.0
    tl.store(out_ptr + row * n + output_row, tl.sum(acc0, axis=1) + bias)
    tl.store(out_ptr + (row + 1) * n + output_row, tl.sum(acc1, axis=1) + bias)
    tl.store(out_ptr + (row + 2) * n + output_row, tl.sum(acc2, axis=1) + bias)
    tl.store(out_ptr + (row + 3) * n + output_row, tl.sum(acc3, axis=1) + bias)
    tl.store(out_ptr + (row + 4) * n + output_row, tl.sum(acc4, axis=1) + bias)
    tl.store(out_ptr + (row + 5) * n + output_row, tl.sum(acc5, axis=1) + bias)


@_jit
def cutlass_linear_fp32_short(
    x_ptr, packed_ptr, escapes_ptr, bias_ptr, rows_ptr, out_ptr,
    n: tl.constexpr, output_n: tl.constexpr, k: tl.constexpr,
    exp_base: tl.constexpr, block_n: tl.constexpr, block_k: tl.constexpr,
    has_bias: tl.constexpr, indexed: tl.constexpr,
):
    """One CTA decodes several short-K output rows and reuses one input row."""
    output_rows = tl.program_id(0) * block_n + tl.arange(0, block_n)
    input_row = tl.program_id(1)
    row_id = (tl.load(rows_ptr + output_rows, output_rows < output_n, other=-1)
              if indexed else output_rows)
    valid_row = (output_rows < output_n) & (row_id >= 0) & (row_id < n)
    row_n = row_id.to(tl.int32)[:, None]
    col = tl.arange(0, block_k)[None, :]
    valid = valid_row[:, None] & (col < k)
    packed_u32 = packed_ptr.to(tl.pointer_type(tl.uint32))
    super_atom = ((row_n // 16) * (k // 64) + col // 64) * 1536
    atom = (col % 64) // 16
    lane = (row_n % 8) * 4 + ((col % 16) % 8) // 2
    slot = ((row_n % 16) // 8) * 2 + ((col % 16) // 8) * 4 + col % 2
    meta_offset = super_atom + 16 * lane + 4 * atom
    low_offset = (super_atom + tl.where(atom < 2, 512, 1024)
                  + 16 * lane + 8 * (atom % 2))
    meta = tl.load(packed_u32 + meta_offset // 4, valid, other=0)
    low0 = tl.load(packed_u32 + low_offset // 4, valid, other=0)
    low1 = tl.load(packed_u32 + low_offset // 4 + 1, valid, other=0)
    low = tl.where(slot < 4, low0 >> (8 * slot), low1 >> (8 * (slot - 4))) & 255
    meta_byte = (meta >> (8 * (slot // 2))) & 255
    high_even = (meta_byte & 0x87) + exp_base
    high_odd = (((meta_byte << 1) & 0x80) | ((meta_byte >> 3) & 0x07)) + exp_base
    high = tl.where(slot % 2 == 0, high_even, high_odd)
    ordinary = (high << 8) | low
    escaped = tl.load(escapes_ptr + low0 * 8 + slot,
                      valid & (meta == 0), other=0).to(tl.uint16, bitcast=True)
    bits = tl.where(meta == 0, escaped.to(tl.uint32), ordinary)
    weight = (bits << 16).to(tl.float32, bitcast=True)
    activation = tl.load(x_ptr + input_row * k + col, col < k, other=0)
    result = tl.sum(tl.fma(weight, activation, 0.), axis=1)
    if has_bias:
        result += tl.load(bias_ptr + row_id, valid_row, other=0)
    tl.store(out_ptr + input_row * output_n + output_rows, result, output_rows < output_n)


@_jit(do_not_specialize=["m"])
def cutlass_linear_bf16_fp32_tc(
    x_ptr, packed_ptr, escapes_ptr, bias_ptr, out_ptr,
    n: tl.constexpr, k: tl.constexpr, m,
    exp_base: tl.constexpr, block_n: tl.constexpr, block_k: tl.constexpr,
    has_bias: tl.constexpr,
):
    """Decode a short-K output tile once for an FP32-accumulating BF16 MMA.

    ``m`` is the runtime row count and is deliberately not specialized: it
    only masks activation loads and the output store, so every width runs the
    same per-element instruction sequence. As a ``tl.constexpr`` it compiled
    one variant per distinct batch width.
    """
    output_rows = tl.program_id(0) * block_n + tl.arange(0, block_n)
    input_rows = tl.program_id(1) * 16 + tl.arange(0, 16)
    row_n = output_rows[:, None]
    col = tl.arange(0, block_k)[None, :]
    valid = (row_n < n) & (col < k)
    packed_u32 = packed_ptr.to(tl.pointer_type(tl.uint32))
    super_atom = ((row_n // 16) * (k // 64) + col // 64) * 1536
    atom = (col % 64) // 16
    lane = (row_n % 8) * 4 + ((col % 16) % 8) // 2
    slot = ((row_n % 16) // 8) * 2 + ((col % 16) // 8) * 4 + col % 2
    meta_offset = super_atom + 16 * lane + 4 * atom
    low_offset = (super_atom + tl.where(atom < 2, 512, 1024)
                  + 16 * lane + 8 * (atom % 2))
    meta = tl.load(packed_u32 + meta_offset // 4, valid, other=0)
    low0 = tl.load(packed_u32 + low_offset // 4, valid, other=0)
    low1 = tl.load(packed_u32 + low_offset // 4 + 1, valid, other=0)
    low = tl.where(slot < 4, low0 >> (8 * slot), low1 >> (8 * (slot - 4))) & 255
    meta_byte = (meta >> (8 * (slot // 2))) & 255
    high_even = (meta_byte & 0x87) + exp_base
    high_odd = (((meta_byte << 1) & 0x80) | ((meta_byte >> 3) & 0x07)) + exp_base
    high = tl.where(slot % 2 == 0, high_even, high_odd)
    ordinary = (high << 8) | low
    escaped = tl.load(escapes_ptr + low0 * 8 + slot,
                      valid & (meta == 0), other=0).to(tl.uint16, bitcast=True)
    bits = tl.where(meta == 0, escaped.to(tl.uint32), ordinary)
    weight = (bits << 16).to(tl.float32, bitcast=True).to(tl.bfloat16)
    activation = tl.load(x_ptr + input_rows[:, None] * k + col,
                         (input_rows[:, None] < m) & (col < k), other=0)
    result = tl.dot(activation, tl.trans(weight))
    if has_bias:
        result += tl.load(bias_ptr + output_rows, output_rows < n, other=0)[None, :]
    tl.store(out_ptr + input_rows[:, None] * n + output_rows[None, :], result,
             (input_rows[:, None] < m) & (output_rows[None, :] < n))


def linear_bf16_fp32(x: torch.Tensor, weight: NF12Weight,
                     bias: torch.Tensor | None = None) -> torch.Tensor:
    """Project BF16 activations from packed weights with FP32 output.

    Short-K full heads use BF16 Tensor Cores with FP32 accumulation. Other
    shapes use the general packed FP32 path without retaining a dense weight.
    """
    _require_triton()
    if not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim < 1:
        raise ValueError("gptqmodel_nfx.nf12.linear_bf16_fp32 needs a CUDA BF16 activation")
    if x.shape[-1] != weight.shape[1] or x.device != weight.device:
        raise ValueError("activation shape/device does not match NF12 weight")
    n, k = weight.shape
    if bias is not None and (bias.dtype != torch.float32 or bias.shape != (n,)
                             or bias.device != x.device):
        raise ValueError("bias must be FP32 [out_features] on the activation device")
    x2 = x.contiguous().view(-1, k)
    m = x2.shape[0]
    if m <= 1 or k > 512 or n < 1024 or m > 16:
        return linear_fp32(x.float(), weight, bias)
    out = torch.empty((*x.shape[:-1], n), dtype=torch.float32, device=x.device)
    if m:
        cutlass_linear_bf16_fp32_tc[(triton.cdiv(n, 16), triton.cdiv(m, 16))](
            x2, weight.packed, weight.escapes, bias if bias is not None else x2,
            out, n, k, m, weight.exp_base, 16, triton.next_power_of_2(k),
            bias is not None, num_warps=8,
        )
    return out


@_jit(do_not_specialize=["m"])
def cutlass_linear_fp32_prefill_gate_tc(
    x_ptr, weight_ptr, bias_ptr, out_ptr,
    m, n: tl.constexpr, k: tl.constexpr,
    has_bias: tl.constexpr,
    block_m: tl.constexpr, block_n: tl.constexpr, block_k: tl.constexpr,
):
    """Use Ampere Tensor Cores with FP32 inputs and exact BF16 weight values.

    Shapes: ``x`` is a contiguous FP32 ``[m, k]`` activation, ``weight`` the
    call-local contiguous BF16 ``[n, k]`` decode of the NF12 gate, ``bias`` an
    optional FP32 ``[n]`` vector and ``out`` a contiguous FP32 ``[m, n]``
    result. The grid is ``(cdiv(m, block_m), cdiv(n, block_n))``; each program
    owns one ``block_m x block_n`` output tile and walks the full ``k`` axis
    in ``block_k`` steps with one TF32x3 ``tl.dot`` per step.

    ``m`` is the prefill row count and is deliberately a runtime argument that
    Triton does not specialize (no ``==1`` or ``%16`` variants). It only
    masks activation loads and output stores; it never enters an address,
    the K loop trip count, the tile shape or the accumulation order. As a
    ``tl.constexpr`` it compiled one variant per distinct prefill width
    (about 1,800 cached variants in production), each new width paying a
    compile or a disk load on the serving path. ``n`` and ``k`` stay
    constexpr: they fix the K-loop bounds, pipelining and vectorization, and
    take one value per gate geometry. A given row therefore runs the same
    per-element instruction sequence for every ``m``, so results are
    bit-identical to the former per-width specializations.
    """
    input_rows = tl.program_id(0) * block_m + tl.arange(0, block_m)
    output_rows = tl.program_id(1) * block_n + tl.arange(0, block_n)
    depth = tl.arange(0, block_k)
    acc = tl.full((block_m, block_n), 0, tl.float32)
    for block in range(tl.cdiv(k, block_k)):
        col = block * block_k + depth
        activation = tl.load(
            x_ptr + input_rows[:, None] * k + col[None, :],
            (input_rows[:, None] < m) & (col[None, :] < k), other=0,
        )
        weight = tl.load(
            weight_ptr + output_rows[:, None] * k + col[None, :],
            (output_rows[:, None] < n) & (col[None, :] < k), other=0,
        )
        acc = tl.dot(activation, tl.trans(weight).to(tl.float32), acc,
                     input_precision="tf32x3")
    if has_bias:
        acc += tl.load(bias_ptr + output_rows, output_rows < n, other=0)[None, :]
    tl.store(out_ptr + input_rows[:, None] * n + output_rows[None, :], acc,
             (input_rows[:, None] < m) & (output_rows[None, :] < n))


def _linear_fp32_prefill_gate(x: torch.Tensor, weight: NF12Weight,
                              bias: torch.Tensor | None) -> torch.Tensor:
    """Decode one BF16 gate only for this call, then run FP32 Tensor Core GEMM."""
    _require_triton()
    n, k = weight.shape
    m = x.numel() // k
    out = torch.empty((*x.shape[:-1], n), dtype=torch.float32, device=x.device)
    dense = weight.decode()
    try:
        cutlass_linear_fp32_prefill_gate_tc[(triton.cdiv(m, 32), triton.cdiv(n, 64))](
            x, dense, bias if bias is not None else x, out,
            m, n, k, bias is not None, 32, 64, 64,
            num_warps=4, num_stages=3,
        )
    finally:
        del dense
    return out


def linear_fp32(x: torch.Tensor, weight: NF12Weight,
                bias: torch.Tensor | None = None,
                rows: torch.Tensor | None = None, *, _staged_b1: bool = False) -> torch.Tensor:
    """FP32 ``x @ weight.T + bias`` directly from packed NF12 storage.

    This is intended for small-row inference projections such as MoE routers,
    compressor scores, and Markov correction. It returns FP32 and never holds
    a persistent BF16 or FP32 weight copy. The reduction is numerically close
    to dense FP32 GEMM but may use a different summation order.
    """
    _require_triton()
    if not x.is_cuda or x.dtype != torch.float32 or x.ndim < 1:
        raise ValueError("gptqmodel_nfx.nf12.linear_fp32 needs a CUDA FP32 activation")
    if x.shape[-1] != weight.shape[1] or x.device != weight.device:
        raise ValueError("activation shape/device does not match NF12 weight")
    if bias is not None and (bias.dtype != torch.float32 or bias.shape != (weight.shape[0],)
                             or bias.device != x.device):
        raise ValueError("bias must be FP32 [out_features] on the activation device")
    if rows is not None and (rows.dtype not in (torch.int32, torch.int64) or rows.ndim != 1
                             or rows.device != x.device):
        raise ValueError("rows must be a 1-D CUDA int32/int64 tensor")
    x2 = x.contiguous().view(-1, weight.shape[1])
    m, k = x2.shape
    n = weight.shape[0]
    output_n = n if rows is None else rows.numel()
    if _staged_b1 and (rows is not None or not 1 <= m <= 8 or
                       (k <= 512 and output_n >= 1024)):
        raise ValueError("linear_fp32_staged_b1 requires 1..8 full rows on the ordinary long-K B1 path")
    # The per-output-row packed kernel wins at decode sizes. On Ampere, the
    # main router uses a call-local BF16 decode and accurate TF32x3 Tensor Core
    # GEMM for prefill. Other prefill shapes use a call-local FP32 cuBLAS GEMM.
    # Neither path retains a dense weight between calls.
    if not _staged_b1 and rows is None and m and (m >= 256 or (m >= 16 and n * k >= 1_000_000)):
        if (n, k) == (384, 5120) and m >= 384 and torch.version.hip is None and (
                torch.cuda.get_device_capability(x.device)[0] >= 8):
            return _linear_fp32_prefill_gate(x2, weight, bias).view(*x.shape[:-1], n)
        # The fused decoder writes FP32 directly, avoiding a transient dense
        # BF16 copy alongside the FP32 GEMM operand.
        dense = weight.decode_fp32()
        result = F.linear(x, dense, bias)
        del dense
        return result
    out = torch.empty((*x.shape[:-1], output_n), dtype=torch.float32, device=x.device)
    if m and output_n:
        gate_view = (_get_gate_view(weight) if rows is None and n in (128, 384) and k == 5120
                     and (m == 1 or (m == 6 and _staged_b1)) else None)
        if gate_view is not None:
            meta, low, escapes = gate_view
            cutlass_linear_fp32_gate_planes[(n,)](
                x2, meta, low, escapes, bias if bias is not None else x2,
                out, n, weight.exp_base, bias is not None, m, 1024, num_warps=4,
            )
        elif k <= 512 and output_n >= 1024 and m == 1:
            # Full short-K heads benefit from eight output rows per CTA;
            # indexed shortlists retain four to limit irregular gathers.
            block_n = 4 if rows is not None else 8
            cutlass_linear_fp32_short[(triton.cdiv(output_n, block_n), m)](
                x2, weight.packed, weight.escapes, bias if bias is not None else x2,
                rows if rows is not None else x2, out,
                n, output_n, k, weight.exp_base, block_n, triton.next_power_of_2(k),
                bias is not None, rows is not None,
                num_warps=4,
            )
        else:
            if _staged_b1 and m == 6 and k > 512:
                cutlass_linear_fp32_six_b1[(n,)](
                    x2, weight.packed, weight.escapes, bias if bias is not None else x2,
                    out, n, k, weight.exp_base, bias is not None, num_warps=4,
                )
            else:
                block_m = 1 if _staged_b1 else min(triton.next_power_of_2(m), 8)
                cutlass_linear_fp32[(output_n, triton.cdiv(m, block_m))](
                    x2, weight.packed, weight.escapes, bias if bias is not None else x2,
                    rows if rows is not None else x2, out,
                    n, output_n, k, m, weight.exp_base, block_m, 256,
                    bias is not None, rows is not None,
                    num_warps=4,
                )
    return out


def linear_fp32_staged_b1(x: torch.Tensor, weight: NF12Weight,
                          bias: torch.Tensor | None = None) -> torch.Tensor:
    """Fuse FP32 staged rows while retaining each ordinary B1 reduction tree."""
    _require_triton()
    return linear_fp32(x, weight, bias, _staged_b1=True)


GATE_ROWS_N = (1, 2, 4, 8)
GATE_ROWS_M = (1, 2, 3, 4, 5, 6)


def gate_rows_error() -> str | None:
    """Why ``linear_fp32_gate_rows`` cannot run in this environment, or None."""
    if triton is None:
        return "linear_fp32_gate_rows needs Triton"
    if gluon is None:
        return "linear_fp32_gate_rows needs triton.experimental.gluon"
    return None


def linear_fp32_gate_rows(x: torch.Tensor, weight: NF12Weight,
                          bias: torch.Tensor | None = None, *,
                          rows_n: int = 2, rows_m: int = 6, unroll: bool = False,
                          out: torch.Tensor | None = None) -> torch.Tensor:
    """FP32 ``x @ weight.T + bias`` for a prepared 128/384x5120 gate, any row count.

    One launch. Every output row is bit-identical to the B1 plane kernel
    (``linear_fp32`` at M=1 and ``linear_fp32_staged_b1`` at M=6) applied to
    that row, so a multi-sequence verifier batch reproduces each sequence's B1
    scores. ``rows_n`` gate rows and ``rows_m`` activation rows share one CTA;
    they change speed only. Requires :func:`prepare_fp32_gate`.
    """
    _require_triton()
    error = gate_rows_error()
    if error is not None:
        raise RuntimeError(error)
    view = _get_gate_view(weight)
    n, k = weight.shape
    if view is None:
        raise ValueError("linear_fp32_gate_rows requires prepare_fp32_gate(weight)")
    if not x.is_cuda or x.dtype != torch.float32 or x.shape[-1] != k or x.device != weight.device:
        raise ValueError("linear_fp32_gate_rows needs a CUDA FP32 [..., 5120] activation on the weight device")
    if rows_n not in GATE_ROWS_N or n % rows_n or rows_m not in GATE_ROWS_M:
        raise ValueError(f"rows_n must be one of {GATE_ROWS_N} dividing {n}; rows_m one of {GATE_ROWS_M}")
    if bias is not None and (bias.dtype != torch.float32 or bias.shape != (n,) or bias.device != x.device):
        raise ValueError("bias must be FP32 [out_features] on the activation device")
    x2 = x.contiguous().view(-1, k)
    m = x2.shape[0]
    if out is None:
        out = torch.empty((*x.shape[:-1], n), dtype=torch.float32, device=x.device)
    elif (out.dtype != torch.float32 or out.shape != (*x.shape[:-1], n)
          or not out.is_contiguous() or out.device != x.device):
        raise ValueError("out must be a contiguous FP32 [..., out_features] tensor on the activation device")
    if m:
        meta, low, escapes = view
        cutlass_linear_fp32_gate_planes_rows[(n // rows_n, triton.cdiv(m, rows_m))](
            x2, meta, low, escapes, bias if bias is not None else x2, out,
            m, n, weight.exp_base, bias is not None, rows_n, rows_m, bool(unroll),
            m % rows_m == 0,
            num_warps=4,
        )
    return out
