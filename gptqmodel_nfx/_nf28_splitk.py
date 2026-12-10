# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Split-K launch for the compensated NF28 projection."""

import torch
import triton
import triton.language as tl

from ._nf28_triton import _load_planes


@triton.jit
def _row_flags(X, Flags, K: tl.constexpr, BLOCK: tl.constexpr):
    m = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    unsafe = tl.full((BLOCK,), False, tl.int1)
    for block in range(triton.cdiv(K, BLOCK)):
        k = block * BLOCK + offsets
        x = tl.load(X + m * K + k, mask=k < K, other=0.)
        mag = x.to(tl.uint32, bitcast=True) & 0x7fffffff
        unsafe |= (mag > 0x41700000) | ((mag != 0) & (mag < 0x32800000))
    tl.store(Flags + m, tl.max(unsafe.to(tl.int32), 0))


@triton.jit
def _partial(
    X, High, Mid, Tail, Outliers, Flags, Partials,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BASE: tl.constexpr, TAG: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr,
):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    m = tl.program_id(1) * BM + tl.arange(0, BM)
    part = tl.program_id(2)
    unsafe = tl.load(Flags + m, mask=m < M, other=0)
    acc = tl.full((BM, BN), 0, tl.float32)
    if tl.max(unsafe, 0):
        # Preserve the entire K reduction order for rows requiring native range.
        if part == 0:
            for k in range(K):
                x = tl.load(X + m * K + k, mask=m < M, other=0.)
                w = _load_planes(High, Mid, Tail, Outliers, k, n, K, N, BASE, TAG)
                acc = tl.fma(x[:, None], w[None, :], acc)
    else:
        k = part * (K // SPLIT) + tl.arange(0, BK)
        for block in range(K // SPLIT // BK):
            kk = k + block * BK
            x = tl.load(X + m[:, None] * K + kk[None, :], mask=m[:, None] < M, other=0.) * 4096.
            w = _load_planes(High, Mid, Tail, Outliers, kk[:, None], n[None, :], K, N, BASE, TAG) * 4096.
            xh = x.to(tl.float16)
            wh = w.to(tl.float16)
            xl = ((x - xh.to(tl.float32)) * 2048.).to(tl.float16)
            wl = ((w - wh.to(tl.float32)) * 2048.).to(tl.float16)
            correction = tl.dot(xh, wl)
            correction = tl.dot(xl, wh, correction)
            acc += tl.dot(xh, wh) + correction * (1. / 2048.)
        acc *= 1. / 16777216.
    tl.store(Partials + (part * M + m[:, None]) * N + n[None, :], acc, mask=m[:, None] < M)


@triton.jit
def _finish(Partials, Bias, Y, MN: tl.constexpr, N: tl.constexpr, SPLIT: tl.constexpr,
            HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    part = tl.arange(0, SPLIT)
    value = tl.sum(tl.load(Partials + part[:, None] * MN + offset[None, :], mask=offset[None, :] < MN, other=0.), 0)
    if HAS_BIAS:
        value += tl.load(Bias + offset % N)
    tl.store(Y + offset, value, mask=offset < MN)


def linear(x, planes, bias):
    m, k = x.shape
    n = planes.high.shape[1]
    bm, bn = (128, 32) if m >= 128 else (64, 64)
    splits = (4, 2, 1) if m >= 128 else (8, 4, 2, 1)
    split = next(s for s in splits if k % (32 * s) == 0)
    with torch.cuda.device(x.device):
        x = x.contiguous()
        flags = torch.empty(m, dtype=torch.int32, device=x.device)
        partials = x.new_empty(split, m, n)
        y = x.new_empty(m, n)
        _row_flags[(m,)](x, flags, k, 1024)
        _partial[(n // bn, triton.cdiv(m, bm), split)](
            x, planes.high, planes.mid, planes.tail, planes.outliers, flags, partials,
            m, n, k, planes.exp_base, planes.tag, bm, bn, 32, split,
            num_warps=4, num_stages=1, enable_fp_fusion=False,
        )
        _finish[(triton.cdiv(y.numel(), 256),)](
            partials, bias.contiguous() if bias is not None else y, y,
            y.numel(), n, split, bias is not None, 256,
        )
    return y
