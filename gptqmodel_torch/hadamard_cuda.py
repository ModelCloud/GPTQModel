# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Mixed-width Hadamard range repair on NVIDIA CUDA."""

import ctypes
import functools
import threading
from pathlib import Path

import torch
from cuda.bindings import driver

from ._nvrtc import _check, compile_cuda


_SOURCE = Path(__file__).with_name("csrc") / "hadamard_repair.cu"
_LOCK = threading.Lock()
_TYPES = (ctypes.c_void_p,) * 3 + (ctypes.c_longlong, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_longlong, ctypes.c_longlong, ctypes.c_double)
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@functools.cache
def _kernel(device, dtype):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE, b"cutlass_hadamard_repair", [
        f"-arch=sm_{major}{minor}", f"-DTYPE={_DTYPES.index(dtype)}",
    ])


def repair_mixed_output(original, factor, output, scale):
    if (original.ndim != 3 or original.shape != output.shape or original.dtype not in _DTYPES
            or not original.is_cuda or torch.version.hip is not None
            or not original.is_contiguous() or not output.is_contiguous()
            or any(x.device != original.device or x.dtype != original.dtype for x in (factor, output))):
        return None
    _, k, inner = original.shape
    width = k * inner
    if factor.shape != (k, k) or not 0 < width < 2**31 - 256 or inner & (inner - 1):
        return None
    n = output.numel()
    if not n:
        return output
    with torch.cuda.device(output.device):
        if torch.cuda.get_device_capability(output.device)[0] < 8:
            return None
        with _LOCK:
            _, kernel = _kernel(output.device, output.dtype)
        args = (original.data_ptr(), factor.data_ptr(), output.data_ptr(), n, width, inner, *factor.stride(), scale)
        stream = torch.cuda.current_stream(output.device).cuda_stream
        _check(driver.cuLaunchKernel(kernel, (n + 255) // 256, 1, 1, 256, 1, 1, 0, stream, (args, _TYPES), 0))
    return output
