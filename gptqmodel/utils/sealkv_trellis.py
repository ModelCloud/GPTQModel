# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone SealKV encoder. Load the persistent kernels only on fallback."""

import ctypes
import functools
from contextlib import nullcontext
from pathlib import Path

import torch


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_CAPABILITY_MAJOR = {}
_NULL_CONTEXT = nullcontext()
_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_GET_DEVICE = getattr(torch._C, "_cuda_getDevice", None)
if _GET_DEVICE is None:
    _GET_DEVICE = torch.cuda.current_device


def _device_context(device):
    return torch.cuda.device(device) if _GET_DEVICE() != device else _NULL_CONTEXT


def _current_stream(device):
    if _RAW_STREAM is not None:
        return _RAW_STREAM(device)
    return torch.cuda.current_stream(device).cuda_stream


def _capability_major(device):
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
    major = _CAPABILITY_MAJOR.get(index)
    if major is None:
        major = torch.cuda.get_device_capability(index)[0]
        _CAPABILITY_MAJOR[index] = major
    return major


def _cuda_rows_supported(tensor):
    return (
        torch.version.cuda is not None
        and tensor.is_cuda
        and tensor.ndim > 0
        and 8 <= tensor.shape[-1] <= 256
        and tensor.shape[-1].bit_count() == 1
        and _capability_major(tensor.device) >= 8
    )


def _check_book(book, device):
    if book.device != device or book.dtype != torch.float32 or book.shape != (1024,) or not book.is_contiguous():
        raise ValueError("SealKV CUDA requires a contiguous 1024-entry FP32 codebook on the input device")


_ENCODE_SOURCE = Path(__file__).resolve().parents[2] / "gptqmodel_ext/sealkv/encode.cu"
_ENCODE_ARGS = (ctypes.c_void_p,) * 3
_NATIVE_ENCODE_MAX_ROWS = {8: 8192, 16: 8192, 32: 4096, 64: 2304, 128: 512, 256: 0}


@functools.cache
def _native_encode_range(device, width, bits):
    """Inclusive row counts where CUDA wins against the persistent encoder."""
    if width >= 128 and torch.cuda.get_device_capability(device) == (12, 1):
        if width == 128:
            return 1, {2: 768, 3: 1024, 4: 3072}[bits]
        if bits == 4:
            return 1, 1 << 20
        # At 2 and 3 bits the persistent encoder wins on tiny and large batches.
        return (256, 576) if bits == 2 else (192, 768)
    return 1, _NATIVE_ENCODE_MAX_ROWS[width]


@functools.cache
def _trellis_kernel(device, width, bits):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_ENCODE_SOURCE, b"cutlass_sealkv_encode", [
        f"-arch=sm_{major}{minor}", f"-DB={bits}", f"-DD={width}", "--fmad=false",
    ])


def _persistent_available():
    from . import sealkv_cuda

    return sealkv_cuda.tl is not None


def standalone_encode_supported(rows):
    """Standalone embedding encoding does not require the fused KV cache kernels."""
    return _cuda_rows_supported(rows) and (driver is not None or _persistent_available())


def encode(rows, bits, book, *, native_only=False):
    if native_only and driver is None:
        raise RuntimeError("Native SealKV requires the CUDA driver")
    if bits not in (2, 3, 4) or rows.dtype != torch.float32 or not standalone_encode_supported(rows):
        raise ValueError("SealKV CUDA encode requires FP32 rows with supported geometry and 2, 3 or 4 bits")
    _check_book(book, rows.device)
    width = rows.shape[-1]
    flat = rows.contiguous().view(-1, width)
    payload = rows.new_empty((len(flat), width * bits // 8), dtype=torch.uint8)
    if not rows.numel():
        return payload.reshape(*rows.shape[:-1], width * bits // 8)
    device = rows.device.index
    lower, upper = _native_encode_range(device, width, bits)
    if driver is not None and (native_only or lower <= len(flat) <= upper or not _persistent_available()):
        with _device_context(device):
            _, kernel = _trellis_kernel(device, width, bits)
            args = (flat.data_ptr(), book.data_ptr(), payload.data_ptr())
            _check(driver.cuLaunchKernel(
                kernel, len(flat), 1, 1, 32, 1, 1, 0, _current_stream(device), (args, _ENCODE_ARGS), 0,
            ))
    else:
        from .sealkv_cuda import _encode_persistent

        _encode_persistent(flat, bits, book, payload)
    return payload.view(*rows.shape[:-1], -1)


class CudaPageCodec:
    """Native K4V4 trellis and replay for immutable, per-request paged KV."""

    @staticmethod
    def supports(rows, bits):
        return (bits == 4 and driver is not None and rows.ndim == 3 and rows.size(-1) == 64
                and rows.dtype in (torch.float16, torch.bfloat16) and _cuda_rows_supported(rows))

    @staticmethod
    def encode(rows, bits, book):
        return encode(rows, bits, book, native_only=True)

    @staticmethod
    def decode(codes, mean, step, scale, bits, book, signs, dtype):
        from .sealkv_cuda import replay

        # The native replay API accepts a leading batch dimension.
        chunk = {"kv_codes": codes.unsqueeze(0), "kv_mean": mean.unsqueeze(0),
                 "kv_step": step.unsqueeze(0), "kv_scale": scale.unsqueeze(0)}
        return replay(chunk, "kv", bits, book, signs, dtype).squeeze(0)
