# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Single-query CUDA attention over a row of independently allocated pages."""

import ctypes
import functools
import threading
from pathlib import Path

import torch
from cuda.bindings import driver

from ._nvrtc import _check, compile_cuda


_COMPILE_LOCK = threading.Lock()
_SOURCE = Path(__file__).with_name("csrc") / "paged_kv.cu"
_TYPES = (ctypes.c_void_p,) * 7 + (ctypes.c_int, ctypes.c_int, ctypes.c_longlong, ctypes.c_float, ctypes.c_int)


@functools.lru_cache(maxsize=None)
def _kernel(device, width, bf16, packed):
    major, minor = torch.cuda.get_device_capability(device)
    flags = [f"-arch=sm_{major}{minor}", f"-DWIDTH={width}", f"-DBF16={int(bf16)}", f"-DPACKED={int(packed)}"]
    if packed:
        flags.append(f"--maxrregcount={40 if width == 64 else 52}")
    return compile_cuda(_SOURCE, b"cutlass_paged_decode", flags)


def decode(q, pages, length, scale, tables=None, layer=None):
    from .paged_kv import SealedRows

    if (q.ndim != 3 or q.size(1) != 1 or q.stride(-1) != 1 or not q.is_cuda
            or q.dtype not in (torch.float16, torch.bfloat16) or len(pages) < 2):
        return None
    # Raw CUDA pointers expose physical storage, not PyTorch view flags.
    q = q.resolve_neg()
    k, v = pages[-1]
    width = q.size(-1)
    if not isinstance(k, torch.Tensor) or k.ndim != 3 or not 1 <= length <= 16:
        return None
    heads = k.size(0)
    if not heads or not q.size(0) or q.size(0) % heads or width not in (64, 128):
        return None
    packed = isinstance(pages[0][0], SealedRows)
    signs = book = None
    if packed:
        signs, book = pages[0][0].signs, pages[0][0].book
        if (signs.shape != (width,) or book.shape != (1024,)
                or any(t.device != q.device or t.dtype != torch.float32 or t.is_neg() or not t.is_contiguous()
                       for t in (signs, book))):
            return None
        # Codes and mean each use one nibble per element. BF16 step
        # and scales add one word per head and per token respectively.
        slot_bytes = heads * 17 * (width // 2 + 2)
    # A request owns the table only until its next seal. Keep strong references
    # to immutable slots and require identity on every hit, including forks.
    table = None
    if packed and tables is not None:
        stream = torch.cuda.current_stream(q.device).cuda_stream
        signature = (q.device, q.dtype, heads, width, stream)
        entry = tables.get(layer)
        if entry is not None:
            previous, slots, candidate = entry
            if (previous == signature and len(slots) == len(pages) - 1
                    and all(a is c and b is d for (a, b), (c, d) in zip(slots, pages))):
                table = candidate
    pointers = []
    for i in range(0 if table is None else len(pages) - 1, len(pages)):
        pair = pages[i]
        if len(pair) != 2:
            return None
        for x in pair:
            if packed and i < len(pages) - 1:
                if (not isinstance(x, SealedRows) or x.bits != 4 or x.book is not book
                        or x.signs is not signs or x.dtype != q.dtype
                        or x.storage is None):
                    return None
                data = x.storage
                if (data.device != q.device or data.dtype != torch.uint8 or data.numel() != slot_bytes
                        or not data.is_contiguous() or data.storage_offset() % 2):
                    return None
                pointers.append(data.data_ptr())
            elif (not isinstance(x, torch.Tensor) or x.shape != (heads, 16, width)
                  or x.dtype != q.dtype or x.device != q.device or x.is_neg() or not x.is_contiguous()):
                return None
            elif i < len(pages) - 1:
                pointers.append(x.data_ptr())
    with torch.cuda.device(q.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        if table is None:
            host = torch.tensor(pointers, dtype=torch.int64, pin_memory=True, device="cpu")
            table = host.to(q.device, non_blocking=True)
            if packed and tables is not None:
                tables[layer] = (signature, tuple((a, b) for a, b in pages[:-1]), table)
        out = torch.empty_like(q, memory_format=torch.contiguous_format)
        with _COMPILE_LOCK:
            _, kernel = _kernel(q.device, width, q.dtype == torch.bfloat16, packed)
        tensors = (q, table, k, v, signs, book, out)
        args = tuple(t.data_ptr() if t is not None else 0 for t in tensors) + (
            len(pages) - 1, length, q.stride(0), width ** -0.5 if scale is None else float(scale), q.size(0) // heads,
        )
        stream = torch.cuda.current_stream(q.device).cuda_stream
        _check(driver.cuLaunchKernel(kernel, q.size(0), 1, 1, 256, 1, 1, 0, stream, (args, _TYPES), 0))
        return out


@functools.cache
def _single_kernel(device, width):
    if torch.cuda.get_device_capability(device)[0] < 8:
        return None
    with _COMPILE_LOCK:
        return _kernel(device, width, True, False)[1]


_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def decode_single(q, k, v, scale, *, length=None):
    """Use the normalized BF16 decoder with only its tail and no page table."""
    if not q.is_cuda or q.dtype != torch.bfloat16 or q.ndim != 3 or k.ndim != 3:
        return None
    queries, steps, width = q.shape
    heads, capacity, channels = k.shape
    length = capacity if length is None else length
    if (width not in (64, 128) or not heads or not queries or queries % heads
            or steps != 1 or q.stride(-1) != 1 or q.is_neg()
            or not 1 <= length <= capacity <= 16 or channels != width
            or v.shape != k.shape or heads * 16 * width >= 2**31
            or (scale is not None and not isinstance(scale, (int, float)))
            or torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)):
        return None
    device = q.device
    strides = (16 * width, width, 1)
    for x in (k, v):
        if x.dtype != torch.bfloat16 or x.device != device or x.is_neg() or x.stride() != strides:
            return None
    if device.index != torch.cuda.current_device():
        with torch.cuda.device(device):
            return decode_single(q, k, v, scale)
    if torch.cuda.is_current_stream_capturing():
        return None
    kernel = _single_kernel(device, width)
    if kernel is None:
        return None
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    args = (q.data_ptr(), 0, k.data_ptr(), v.data_ptr(), 0, 0, out.data_ptr(),
            0, length, q.stride(0), width ** -0.5 if scale is None else float(scale), queries // heads)
    stream = _RAW_STREAM(device.index) if _RAW_STREAM else torch.cuda.current_stream().cuda_stream
    _check(driver.cuLaunchKernel(kernel, queries, 1, 1, 256, 1, 1, 0, stream, (args, _TYPES), 0))
    return out
