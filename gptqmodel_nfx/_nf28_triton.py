# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Opt-in, compensated FP16 matrix products on losslessly packed NF28 planes."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from . import _nf28_cuda


@triton.jit
def cutlass_weight(High, Mid, Tail, Outliers, offset, BASE: tl.constexpr, TAG: tl.constexpr):
    high = tl.load(High + offset).to(tl.uint32)
    mid = tl.load(Mid + offset).to(tl.uint32)
    pair = tl.load(Tail + offset // 2).to(tl.uint32)
    low = (mid << 4) | ((pair >> (4 * (offset % 2))) & 15)
    exponent = ((high >> 11) & 15) + 2 * BASE
    bits = ((high & 32768) << 16) | (exponent << 23) | ((high & 2047) << 12) | low
    if TAG >= 0:
        if TAG < 65536:
            escaped = high == TAG
            index = low
        else:
            bank = high - (TAG & 65535)
            escaped = bank <= (TAG >> 16)
            index = (bank << 12) | low
        raw = tl.load(Outliers + index, mask=escaped, other=0).to(tl.uint32)
        bits = tl.where(escaped, raw, bits)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def cutlass_load_planes(High, Mid, Tail, Outliers, kk, nn, K: tl.constexpr, N: tl.constexpr,
                 BASE: tl.constexpr, TAG: tl.constexpr):
    if TAG == -2:
        tile = (kk // 64) * (N // 64) + nn // 64
        local = kk % 64 * 64 + nn % 64
        offset = tile * 4096 + local
        group = tile * 32 + (kk % 64 // 8) * 4 + nn % 64 // 16
        ids = Outliers.to(tl.pointer_type(tl.int16))
        adjustments = Outliers.to(tl.pointer_type(tl.int8)) + K * N // 64
        index = tl.load(ids + group).to(tl.int32)
        corr = tl.load(adjustments + index * 128 + (kk % 8) * 16 + nn % 16).to(tl.int32)
        h = tl.load(High + offset).to(tl.uint32)
        mid = tl.load(Mid + offset).to(tl.uint32)
        pair = tl.load(Tail + offset // 2).to(tl.uint32)
        exp = ((h >> 11) & 15) + BASE * 2 + (corr << 4)
        bits = ((h & 32768) << 16) | (exp << 23) | ((h & 2047) << 12)
        bits |= (mid << 4) | ((pair >> (4 * (nn % 2))) & 15)
        return bits.to(tl.float32, bitcast=True)
    else:
        return cutlass_weight(High, Mid, Tail, Outliers, kk * N + nn, BASE, TAG)


@triton.jit
def cutlass_linear(
    X, High, Mid, Tail, Outliers, Bias, Y, Flags,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BASE: tl.constexpr, TAG: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, HAS_BIAS: tl.constexpr, WEIGHT_SCALE: tl.constexpr,
    SPLIT: tl.constexpr = 1,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    part = tl.program_id(2)
    k = part * (K // SPLIT) + tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    unsafe = tl.full((BM, BK), False, tl.int1)
    for block in range(K // SPLIT // BK):
        kk = block * BK + k
        w = cutlass_load_planes(High, Mid, Tail, Outliers, kk[:, None], n[None, :], K, N, BASE, TAG)
        x = tl.load(X + m[:, None] * K + kk[None, :], mask=m[:, None] < M, other=0.)
        # Unsigned bit comparisons also catch infinity and all NaN payloads.
        mag = x.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
        unsafe |= (mag > 0x41700000) | ((mag != 0) & (mag < 0x32800000))
        x = x * 4096.
        w = w * WEIGHT_SCALE
        xh = x.to(tl.float16)
        wh = w.to(tl.float16)
        xl = ((x - xh.to(tl.float32)) * 2048.).to(tl.float16)
        wl = ((w - wh.to(tl.float32)) * 2048.).to(tl.float16)
        cross = tl.dot(xh, wl)
        cross = tl.dot(xl, wh, cross)
        # Finish each tile in FP32 to avoid long tensor-core accumulations.
        partial = tl.dot(xh, wh) + cross * (1. / 2048.)
        acc += partial
    acc *= 1. / (4096. * WEIGHT_SCALE)
    if SPLIT > 1:
        if tl.program_id(1) == 0:
            tl.store(Flags + part * M + m, tl.max(unsafe.to(tl.int32), 1), mask=m < M)
    elif tl.max(tl.max(unsafe.to(tl.int32), 1), 0):
        # Compute the whole tile in FP32 if a narrowed operand could overflow,
        # underflow, or propagate an invalid value into the residual.
        acc = tl.full((BM, BN), 0, tl.float32)
        for kk in range(K):
            x = tl.load(X + m * K + kk, mask=m < M, other=0.)
            w = cutlass_load_planes(High, Mid, Tail, Outliers, kk, n, K, N, BASE, TAG)
            acc = tl.fma(x[:, None], w[None, :], acc)
    if HAS_BIAS:
        acc += tl.load(Bias + n)[None, :]
    tl.store(Y + (part * M + m[:, None]) * N + n[None, :], acc, mask=m[:, None] < M)


@triton.jit
def cutlass_finish_small_prefill(
    X, High, Mid, Tail, Outliers, Partials, Flags, Bias, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BASE: tl.constexpr, TAG: tl.constexpr,
    SPLIT: tl.constexpr, BN: tl.constexpr, HAS_BIAS: tl.constexpr,
):
    m = tl.program_id(1)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    part = tl.arange(0, SPLIT)
    if tl.max(tl.load(Flags + part * M + m), 0):
        # A value outside the FP16 window in any partition requires the complete FP32 dot.
        value = tl.full((BN,), 0, tl.float32)
        for k in range(K):
            x = tl.load(X + m * K + k)
            w = cutlass_load_planes(High, Mid, Tail, Outliers, k, n, K, N, BASE, TAG)
            value = tl.fma(x, w, value)
    else:
        value = tl.sum(tl.load(Partials + (part[:, None] * M + m) * N + n[None, :]), 0)
    if HAS_BIAS:
        value += tl.load(Bias + n)
    tl.store(Y + m * N + n, value)


@triton.jit
def cutlass_gemv_partial(
    X, High, Mid, Tail, Outliers, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BASE: tl.constexpr, TAG: tl.constexpr, SPLIT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    m = tl.program_id(1)
    part = tl.program_id(2)
    k = part * (K // SPLIT) + tl.arange(0, BK)
    acc = tl.full((BN,), 0, tl.float32)
    for block in range(K // SPLIT // BK):
        kk = k + block * BK
        w = cutlass_load_planes(High, Mid, Tail, Outliers, kk[:, None], n[None, :], K, N, BASE, TAG)
        x = tl.load(X + m * K + kk)
        acc += tl.sum(x[:, None] * w, axis=0)
    tl.store(Y + (part * M + m) * N + n, acc)


def _gemv(x, planes, bias):
    from ._nf28_splitk import _finish

    m, k = x.shape
    n = planes.high.shape[1]
    splits = (64, 32, 16, 8, 4, 2, 1) if torch.version.hip else (16, 8, 4, 2, 1)
    split = next(s for s in splits if k % (s * 64) == 0)
    with torch.cuda.device(x.device):
        partials = x.new_empty(split, m, n)
        y = x.new_empty(m, n)
        cutlass_gemv_partial[(n // 64, m, split)](
            x.contiguous(), planes.high, planes.mid, planes.tail, planes.outliers, partials,
            m, n, k, planes.exp_base, planes.tag, split, 64, 64,
            num_warps=4, enable_fp_fusion=False,
        )
        _finish(partials, bias.contiguous() if bias is not None else None, y)
    return y


def try_linear(x, planes, bias=None):
    """Return an inference-only FP32 projection or None for native fallback."""
    if (
        x.ndim != 2 or x.dtype != torch.float32 or not x.is_cuda
        or x.device != planes.high.device or x.shape[1] != planes.high.shape[0]
        or x.shape[0] < 1 or torch.is_autocast_enabled(x.device.type)
        or torch.get_float32_matmul_precision() != "highest"
        or (torch.is_grad_enabled() and (x.requires_grad or (bias is not None and bias.requires_grad)))
    ):
        return None
    m, k = x.shape
    n = planes.high.shape[1]
    if n % 64 or k % 64 or max(k * n, triton.cdiv(m, 128) * 128 * max(k, n), (64 if m <= 4 else 8) * m * n) >= (1 << 31):
        return None
    if bias is not None and (bias.dtype != x.dtype or bias.device != x.device or bias.shape != (n,)):
        return None
    if torch.version.hip:
        arch = torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0]
        if arch not in ("gfx1200", "gfx1201"):
            return None
    elif torch.cuda.get_device_capability(x.device) != (8, 9):
        return None
    if m <= 4:
        return _gemv(x, planes, bias)
    if not planes.wmma_safe:
        return None
    profiled = k in (4096, 8192) and n in (4096, 8192)
    small = not torch.version.hip and m <= 32 and profiled
    if not small and (torch.version.hip or m < 128 or (m in (128, 256) and profiled)
                      or (m == 1024 and k == n == 8192)):
        from ._nf28_splitk import linear

        return linear(x, planes, bias)
    # Larger prefills reuse each decoded weight tile across twice as many rows.
    bm, bn, bk, warps = (128, 64, 32, 8) if m >= 512 and n >= 4096 else (64, 64, 64, 4)
    with torch.cuda.device(x.device):
        y = torch.empty((m, n), dtype=x.dtype, device=x.device)
        split = 8 if small else 1
        if small:
            bm, bn, bk, warps = max(16, triton.next_power_of_2(m)), 64, 32, 4
        partials = x.new_empty(split, m, n) if small else y
        flags = x.new_empty(split, m, dtype=torch.int32) if small else y
        x = x.contiguous()
        bias_arg = bias.contiguous() if bias is not None else y
        cutlass_linear[(triton.cdiv(m, bm), n // bn, split)](
            x, planes.high, planes.mid, planes.tail, planes.outliers, bias_arg, partials, flags,
            m, n, k, planes.exp_base, planes.tag, bm, bn, bk, bias is not None and not small,
            WEIGHT_SCALE=planes.weight_scale, SPLIT=split, num_warps=warps, num_stages=1, enable_fp_fusion=False,
        )
        if small:
            # Unescaped flat planes have a faster unsafe-row path in Triton.
            if _nf28_cuda.driver is not None and planes.tag != -1:
                return _nf28_cuda.finish_small_prefill(
                    x, planes, partials, flags, bias_arg if bias is not None else None, y,
                )
            cutlass_finish_small_prefill[(n // bn, m)](
                x, planes.high, planes.mid, planes.tail, planes.outliers, partials, flags, bias_arg, y,
                m, n, k, planes.exp_base, planes.tag, split, bn, bias is not None,
                num_warps=4, enable_fp_fusion=False,
            )
    return y


@triton.jit
def cutlass_decode(High, Mid, Tail, Outliers, W, K: tl.constexpr, N: tl.constexpr, BASE: tl.constexpr, TAG: tl.constexpr):
    k = tl.program_id(0) * 32 + tl.arange(0, 32)
    n = tl.program_id(1) * 32 + tl.arange(0, 32)
    w = cutlass_load_planes(High, Mid, Tail, Outliers, k[:, None], n[None, :], K, N, BASE, TAG)
    tl.store(W + n[:, None] * K + k[None, :], tl.trans(w))


def decode_planes(planes):
    """Decode a 64-aligned runtime layout directly to contiguous canonical FP32 rows."""
    k, n = planes.high.shape
    with torch.cuda.device(planes.high.device):
        result = torch.empty((n, k), device=planes.high.device, dtype=torch.float32)
        cutlass_decode[(k // 32, n // 32)](
            planes.high, planes.mid, planes.tail, planes.outliers, result, k, n, planes.exp_base, planes.tag,
        )
    return result
