# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NVRTC kernels consuming aligned, lossless NF28 planes."""

import ctypes
import functools
from pathlib import Path

import torch


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


@functools.cache
def _kernel(device, layout, name):
    source = Path(__file__).resolve().parents[1] / "gptqmodel_ext/nfx/nf28_decode.cu"
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(source, name, [f"-arch=sm_{major}{minor}", f"-DLAYOUT={layout}"])


_DECODE_TYPES = (ctypes.c_void_p,) * 5 + (ctypes.c_int,) * 2 + (ctypes.c_uint,) * 2


def can_decode(planes):
    """Only canonical, contiguous runtime planes satisfy the CUDA load layout."""
    k, n = planes.high.shape
    if not (driver is not None and k > 0 and 0 < n <= 65535 * 64):
        return False
    if (planes.high.dtype != torch.uint16 or planes.mid.dtype != torch.uint8
            or planes.tail.dtype != torch.uint8 or planes.outliers.dtype != torch.int32
            or planes.mid.shape != (k, n) or planes.tail.shape != (k, n // 2)):
        return False
    return all(t.device == planes.high.device and t.is_contiguous() and not t.is_neg()
               for t in (planes.high, planes.mid, planes.tail, planes.outliers))


def decode_planes(planes):
    """Restore FP32 bit patterns, including signed zero and NaN payloads."""
    k, n = planes.high.shape
    device = planes.high.device
    with torch.cuda.device(device):
        _, kernel = _kernel(device, min(planes.tag, 0), b"cutlass_nf28_decode")
        result = torch.empty((n, k), device=device, dtype=torch.float32)
        args = (planes.high.data_ptr(), planes.mid.data_ptr(), planes.tail.data_ptr(),
                planes.outliers.data_ptr(), result.data_ptr(), k, n, planes.exp_base * 2, planes.tag)
        stream = torch.cuda.current_stream(device).cuda_stream
        _check(driver.cuLaunchKernel(kernel, k // 64, n // 64, 1, 256, 1, 1, 0, stream, (args, _DECODE_TYPES), 0))
    return result


_FINISH_TYPES = (ctypes.c_void_p,) * 9 + (ctypes.c_int,) * 3 + (ctypes.c_uint,) * 2


def finish_small_prefill(x, planes, partials, flags, bias, y):
    """Finish an eight-way compensated prefill on the caller's current stream."""
    m, k = x.shape
    n = y.shape[1]
    _, kernel = _kernel(x.device, min(planes.tag, 0), b"cutlass_nf28_finish_small")
    args = (planes.high.data_ptr(), planes.mid.data_ptr(), planes.tail.data_ptr(), planes.outliers.data_ptr(),
            x.data_ptr(), partials.data_ptr(), flags.data_ptr(), bias.data_ptr() if bias is not None else 0,
            y.data_ptr(), m, k, n, planes.exp_base * 2, planes.tag)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    _check(driver.cuLaunchKernel(kernel, n // 64, m, 1, 64, 1, 1, 0, stream, (args, _FINISH_TYPES), 0))
    return y
