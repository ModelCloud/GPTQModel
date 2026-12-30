# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Operation-local QQQ activation quantization with FP32 scales."""

import ctypes
import functools
import threading
from pathlib import Path

import torch

from ...quantization.qqq_activation import QQQ_ACTIVATION_DTYPES, qqq_activation_quantize


try:
    from cuda.bindings import driver

    from gptqmodel_torch._nvrtc import _check, compile_cuda
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[3] / "gptqmodel_ext" / "qqq" / "activation.cu"
_LOCK = threading.Lock()
_TYPES = (ctypes.c_void_p,) * 3 + (ctypes.c_int,)
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@functools.cache
def _kernel(device, dtype, threads, items, vec):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE, b"cutlass_qqq_quantize", [
        f"-arch=sm_{major}{minor}", f"-DTYPE={_DTYPES.index(dtype)}",
        f"-DTHREADS={threads}", f"-DITEMS={items}", f"-DVEC={vec}", "--ftz=false",
    ])


@functools.cache
def _supported(device):
    return torch.cuda.get_device_capability(device)[0] >= 8


def dynamic_quant(x):
    if (driver is None or not x.is_cuda or torch.version.hip is not None
            or x.dtype not in QQQ_ACTIVATION_DTYPES or not x.ndim or not 0 < x.size(-1) <= 32768
            or x.numel() // x.size(-1) >= 2**31 or not _supported(x.device)):
        return qqq_activation_quantize(x)
    width = x.size(-1)
    x = x.contiguous()
    codes = torch.empty_like(x, dtype=torch.int8)
    scales = torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32)
    rows = x.numel() // width
    if rows:
        threads = 128 if width <= 2048 else 256 if width <= 8192 else 512 if width <= 16384 else 1024
        # Both the base and every row must support an aligned vector load.
        vec = 4 if width % 4 == 0 and x.data_ptr() % (4 * x.element_size()) == 0 else 1
        items = ((width + threads * vec - 1) // (threads * vec)) * vec
        with torch.cuda.device(x.device):
            with _LOCK:
                _, kernel = _kernel(x.device, x.dtype, threads, items, vec)
            args = (x.data_ptr(), codes.data_ptr(), scales.data_ptr(), width)
            stream = torch.cuda.current_stream(x.device).cuda_stream
            _check(driver.cuLaunchKernel(kernel, rows, 1, 1, threads, 1, 1, 0, stream, (args, _TYPES), 0))
    return codes, scales
