# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Split-K launch for the compensated NF28 projection."""

import ctypes
import functools
from pathlib import Path

import torch
import triton
import triton.language as tl

from ._nf28_triton import cutlass_load_planes


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


@triton.jit
def cutlass_row_flags(X, Flags, K: tl.constexpr, BLOCK: tl.constexpr, Limbs=None):
    m = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    unsafe = tl.full((BLOCK,), False, tl.int1)
    for block in range(triton.cdiv(K, BLOCK)):
        k = block * BLOCK + offsets
        x = tl.load(X + m * K + k, mask=k < K, other=0.)
        if Limbs is not None:
            # Pack both activation components once for reuse across output tiles.
            scaled = x * 4096.
            high = scaled.to(tl.float16)
            low = ((scaled - high.to(tl.float32)) * 2048.).to(tl.float16)
            pair = high.to(tl.uint16, bitcast=True).to(tl.uint32) | (low.to(tl.uint16, bitcast=True).to(tl.uint32) << 16)
            tl.store(Limbs + m * K + k, pair, mask=k < K)
        mag = x.to(tl.uint32, bitcast=True) & 0x7fffffff
        unsafe |= (mag > 0x41700000) | ((mag != 0) & (mag < 0x32800000))
    tl.store(Flags + m, tl.max(unsafe.to(tl.int32), 0))


@functools.cache
def _flags_kernel(device):
    source = Path(__file__).resolve().parents[1] / "gptqmodel_ext/nfx/nf28_flags.cu"
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(source, b"cutlass_nf28_flags", [f"-arch=sm_{major}{minor}"])


_FLAG_TYPES = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int)


def _row_flags(inputs, flags, limbs):
    rows, width = inputs.shape
    # Wide prefill packs both limbs faster in the existing fused path.
    if torch.version.hip or driver is None or limbs is not None:
        cutlass_row_flags[(rows,)](inputs, flags, width, 1024, limbs)
        return
    _, kernel = _flags_kernel(inputs.device)
    stream = torch.cuda.current_stream(inputs.device).cuda_stream
    args = (inputs.data_ptr(), flags.data_ptr(), width)
    _check(driver.cuLaunchKernel(kernel, rows, 1, 1, 256, 1, 1, 0, stream, (args, _FLAG_TYPES), 0))


@triton.jit
def cutlass_partial(
    X, High, Mid, Tail, Outliers, Flags, Partials,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BASE: tl.constexpr, TAG: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr, WEIGHT_SCALE: tl.constexpr = 4096,
    Limbs=None, DirectBias=None,
):
    if Limbs is not None:
        m = tl.program_id(0) * BM + tl.arange(0, BM)
        n = tl.program_id(1) * BN + tl.arange(0, BN)
    else:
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
                w = cutlass_load_planes(High, Mid, Tail, Outliers, k, n, K, N, BASE, TAG)
                acc = tl.fma(x[:, None], w[None, :], acc)
    else:
        k = part * (K // SPLIT) + tl.arange(0, BK)
        for block in range(K // SPLIT // BK):
            kk = k + block * BK
            if Limbs is not None:
                pair = tl.load(Limbs + m[:, None] * K + kk[None, :], mask=m[:, None] < M, other=0)
                xh = pair.to(tl.uint16).to(tl.float16, bitcast=True)
                xl = (pair >> 16).to(tl.uint16).to(tl.float16, bitcast=True)
            else:
                x = tl.load(X + m[:, None] * K + kk[None, :], mask=m[:, None] < M, other=0.) * 4096.
                xh = x.to(tl.float16)
                xl = ((x - xh.to(tl.float32)) * 2048.).to(tl.float16)
            w = cutlass_load_planes(High, Mid, Tail, Outliers, kk[:, None], n[None, :], K, N, BASE, TAG) * WEIGHT_SCALE
            wh = w.to(tl.float16)
            wl = ((w - wh.to(tl.float32)) * 2048.).to(tl.float16)
            correction = tl.dot(xh, wl)
            correction = tl.dot(xl, wh, correction)
            acc += tl.dot(xh, wh) + correction * (1. / 2048.)
        acc *= 1. / (4096. * WEIGHT_SCALE)
    if DirectBias is not None:
        acc += tl.load(DirectBias + n)[None, :]
    tl.store(Partials + (part * M + m[:, None]) * N + n[None, :], acc, mask=m[:, None] < M)


@triton.jit
def cutlass_finish(Partials, Bias, Y, MN: tl.constexpr, N: tl.constexpr, SPLIT: tl.constexpr,
            HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    part = tl.arange(0, SPLIT)
    value = tl.sum(tl.load(Partials + part[:, None] * MN + offset[None, :], mask=offset[None, :] < MN, other=0.), 0)
    if HAS_BIAS:
        value += tl.load(Bias + offset % N)
    tl.store(Y + offset, value, mask=offset < MN)


@functools.cache
def _finish_kernel(device, split):
    source = Path(__file__).resolve().parents[1] / "gptqmodel_ext/nfx/nf28_finish.cu"
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(source, b"cutlass_nf28_finish", [f"-arch=sm_{major}{minor}", f"-DSPLIT={split}"])


_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_FINISH_TYPES = (ctypes.c_void_p,) * 3 + (ctypes.c_int,) * 2


def _finish(partials, bias, y):
    """Reduce fresh, aligned FP32 split-K buffers on the caller's current device."""
    split, _, n = partials.shape
    if torch.version.hip or driver is None:
        cutlass_finish[(triton.cdiv(y.numel(), 256),)](
            partials, bias if bias is not None else y, y,
            y.numel(), n, split, bias is not None, 256,
        )
        return
    _, kernel = _finish_kernel(y.device, split)
    stream = _RAW_STREAM(y.device.index) if _RAW_STREAM else torch.cuda.current_stream(y.device).cuda_stream
    count = y.numel() // 4
    args = (partials.data_ptr(), bias.data_ptr() if bias is not None else 0, y.data_ptr(), count, n // 4)
    _check(driver.cuLaunchKernel(kernel, (count + 127) // 128, 1, 1, 128, 1, 1, 0, stream, (args, _FINISH_TYPES), 0))


def linear(x, planes, bias):
    m, k = x.shape
    n = planes.high.shape[1]
    bm, bn = (128, 32) if m >= 128 else (64, 64)
    splits = (4, 2, 1) if m >= 128 else (8, 4, 2, 1)
    profiled = k in (4096, 8192) and n in (4096, 8192)
    if not torch.version.hip and profiled and m <= 128:
        bm = min(64, max(16, triton.next_power_of_2(m)))
        bn = 64
        splits = (8,)
    elif not torch.version.hip and profiled and m == 256:
        bm, bn, splits = 128, 64, (2,)
    elif torch.version.hip and n == k == 4096 and m <= 16:
        bm, bn, splits = 32, 64, (16,)
    ada_wide = not torch.version.hip and m == 1024 and k == n == 8192
    hip_rect = bool(torch.version.hip) and (m, k, n) == (128, 4096, 8192)
    presplit = bool(torch.version.hip and profiled and m >= 256) or hip_rect or ada_wide
    bk, warps = 32, 4
    launch_options = {}
    if ada_wide:
        bm, bn, bk, warps, splits = 128, 64, 32, 8, (1,)
    elif not torch.version.hip and (m, k, n) == (64, 8192, 4096):
        bk, splits = 64, (4,)
    elif presplit:
        from triton.backends.amd.compiler import HIPOptions

        if hasattr(HIPOptions, "wgp_cu_mode"):
            launch_options["wgp_cu_mode"] = "cu"
        bm, bn, bk, warps = 128, 64, 64, 8
        splits = (1,) if m >= 512 or hip_rect else (2,)
    split = next(s for s in splits if k % (bk * s) == 0)
    with torch.cuda.device(x.device):
        x = x.contiguous()
        # Reuse a 16 MiB activation workspace across the two halves of wide
        # Ada prefill. Both launches write directly into the final output.
        batch = 512 if ada_wide else m
        flags = x.new_empty(batch, dtype=torch.int32)
        y = x.new_empty(m, n)
        partials = None if split == 1 else x.new_empty(split, m, n)
        limbs = x.new_empty((batch, k), dtype=torch.uint32) if presplit else None
        m_tiles, n_tiles = triton.cdiv(batch, bm), n // bn
        grid = (m_tiles, n_tiles, split) if presplit else (n_tiles, m_tiles, split)
        bias = bias.contiguous() if bias is not None else None
        for start in range(0, m, batch):
            inputs = x[start:start + batch] if ada_wide else x
            destination = partials if partials is not None else y[start:start + batch]
            _row_flags(inputs, flags, limbs)
            cutlass_partial[grid](
                inputs, planes.high, planes.mid, planes.tail, planes.outliers, flags, destination,
                batch, n, k, planes.exp_base, planes.tag, bm, bn, bk, split,
                WEIGHT_SCALE=planes.weight_scale, Limbs=limbs, DirectBias=bias if split == 1 else None,
                num_warps=warps, num_stages=1, enable_fp_fusion=False, **launch_options,
            )
        if partials is None:
            return y
        _finish(partials, bias, y)
    return y
