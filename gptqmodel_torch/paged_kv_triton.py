# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Single-query CUDA attention over a row of independently allocated pages."""

import threading

import torch
import triton
import triton.language as tl


# Serialize JIT cache misses on free-threaded Python.
_LAUNCH_LOCK = threading.Lock()


@triton.jit
def cutlass_hadamard(x, D: tl.constexpr, LOG: tl.constexpr):
    d = tl.arange(0, D)
    for i in tl.static_range(LOG):
        other = tl.gather(x, d ^ (1 << i), axis=0)
        x = tl.where((d & (1 << i)) == 0, x + other, other - x)
    return x * (1.0 / tl.sqrt(float(D)))


@triton.jit
def cutlass_unpack(table, book, h, D: tl.constexpr):
    codes = tl.load(table).to(tl.pointer_type(tl.uint8))
    mean = tl.load(table + 1).to(tl.pointer_type(tl.uint8))
    step = tl.load(table + 2).to(tl.pointer_type(tl.bfloat16))
    scale = tl.load(table + 3).to(tl.pointer_type(tl.bfloat16))
    d = tl.arange(0, D)
    t = h * 16 + tl.arange(0, 16)
    byte = d // 2
    shift = (d % 2) * 4
    base = codes + t[:, None] * (D // 2)
    lo = tl.load(base + byte[None, :]).to(tl.int32)
    hi = tl.load(base + ((byte + 1) % (D // 2))[None, :]).to(tl.int32)
    index = ((lo | (hi << 8)) >> shift[None, :]) & 1023
    levels = tl.load(mean + h * (D // 2) + byte).to(tl.int32)
    offset = (((levels >> shift) & 15) - 8) * tl.load(step + h).to(tl.float32)
    return tl.load(book + index) * tl.load(scale + t).to(tl.float32)[:, None] + offset[None, :]


@triton.jit
def cutlass_paged_decode(Q, Table, K, V, Signs, Book, Out, count, length, stride, factor,
                         GROUP: tl.constexpr, D: tl.constexpr, LOG: tl.constexpr, PACKED: tl.constexpr):
    head = tl.program_id(0)
    h = head // GROUP
    d = tl.arange(0, D)
    t = tl.arange(0, 16)
    offsets = (h * 16 + t[:, None]) * D + d[None, :]
    q = tl.load(Q + head * stride + d).to(tl.float32)
    if PACKED:
        signs = tl.load(Signs + d)
        query = cutlass_hadamard(q, D, LOG) * signs
    else:
        query = q
    acc = tl.full((D,), 0, tl.float32)
    maximum = -float("inf")
    denom = 0.0
    for i in range(count):
        if PACKED:
            k = cutlass_unpack(Table + i * 8, Book, h, D)
            v = cutlass_unpack(Table + i * 8 + 4, Book, h, D)
        else:
            k = tl.load(tl.load(Table + i * 2).to(K.dtype) + offsets).to(tl.float32)
            v = tl.load(tl.load(Table + i * 2 + 1).to(V.dtype) + offsets).to(tl.float32)
        logits = tl.sum(k * query[None, :], 1) * factor
        new_max = tl.maximum(maximum, tl.max(logits, 0))
        weight = tl.exp(logits - new_max)
        alpha = tl.exp(maximum - new_max)
        acc = acc * alpha + tl.sum(v * weight[:, None], 0)
        denom = denom * alpha + tl.sum(weight, 0)
        maximum = new_max
    if PACKED:
        acc = cutlass_hadamard(acc * signs, D, LOG)
    valid = t < length
    keys = tl.load(K + offsets, valid[:, None], 0).to(tl.float32)
    values = tl.load(V + offsets, valid[:, None], 0).to(tl.float32)
    scores = tl.where(valid, tl.sum(keys * q[None, :], 1) * factor, -float("inf"))
    peak = tl.maximum(maximum, tl.max(scores, 0))
    weights = tl.exp(scores - peak)
    decay = tl.exp(maximum - peak)
    result = (acc * decay + tl.sum(values * weights[:, None], 0)) / (denom * decay + tl.sum(weights, 0))
    tl.store(Out + head * D + d, result)


def decode(q, pages, length, scale):
    from .paged_kv import SealedRows

    if (q.ndim != 3 or q.size(1) != 1 or q.stride(-1) != 1 or not q.is_cuda
            or q.dtype not in (torch.float16, torch.bfloat16) or len(pages) < 2):
        return None
    k, v = pages[-1]
    width = q.size(-1)
    if not isinstance(k, torch.Tensor) or k.ndim != 3 or not 1 <= length <= 16:
        return None
    heads = k.size(0)
    if not heads or q.size(0) % heads or width not in (64, 128):
        return None
    packed = isinstance(pages[0][0], SealedRows)
    signs = book = None
    if packed:
        signs, book = pages[0][0].signs, pages[0][0].book
        if (signs.shape != (width,) or book.shape != (1024,)
                or any(t.device != q.device or t.dtype != torch.float32 or not t.is_contiguous()
                       for t in (signs, book))):
            return None
        layout = (((heads, 16, width // 2), torch.uint8), ((heads, 1, width // 2), torch.uint8),
                  ((heads, 1, 1), torch.bfloat16), ((heads, 16, 1), torch.bfloat16))
    pointers = []
    for i, pair in enumerate(pages):
        for x in pair:
            if packed and i < len(pages) - 1:
                if (not isinstance(x, SealedRows) or x.bits != 4 or x.book is not book
                        or x.signs is not signs or x.dtype != q.dtype
                        or len(x.fields) != 4):
                    return None
                if any(t.shape != shape or t.dtype != dtype or t.device != q.device or not t.is_contiguous()
                       for t, (shape, dtype) in zip(x.fields, layout)):
                    return None
                pointers.extend(t.data_ptr() for t in x.fields)
            elif (not isinstance(x, torch.Tensor) or x.shape != (heads, 16, width)
                  or x.dtype != q.dtype or x.device != q.device or not x.is_contiguous()):
                return None
            elif i < len(pages) - 1:
                pointers.append(x.data_ptr())
    with torch.cuda.device(q.device), _LAUNCH_LOCK:
        if torch.cuda.is_current_stream_capturing():
            return None
        table = torch.tensor(pointers, dtype=torch.int64, pin_memory=True, device="cpu").to(q.device, non_blocking=True)
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        cutlass_paged_decode[(q.size(0),)](
            q, table, k, v, signs, book, out, len(pages) - 1, length, q.stride(0),
            width ** -0.5 if scale is None else scale, q.size(0) // heads, width, width.bit_length() - 1, packed,
        )
        return out
