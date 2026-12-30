# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MACaQ MXFP4 decoding directly into the consuming matrix dtype."""

import ctypes
import functools
from pathlib import Path

import torch


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[2] / "gptqmodel_ext/macaq/dequant.cu"
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_TYPES = (ctypes.c_void_p,) * 3 + (ctypes.c_longlong,)


@functools.cache
def supported(device, dtype):
    return (driver is not None and torch.version.hip is None and device.type == "cuda"
            and dtype in _DTYPES and (dtype != torch.bfloat16 or torch.cuda.get_device_capability(device)[0] >= 8))


@functools.cache
def _kernel(device, dtype, vec):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE, b"cutlass_macaq_dequant", [
        f"-arch=sm_{major}{minor}", f"-DTYPE={_DTYPES.index(dtype)}", f"-DVEC={vec}", "--ftz=false",
    ])


def decode(packed, scales, dtype):
    """Expand MXFP4 into the caller's matrix dtype without a cast plane."""
    rows, half_k = packed.shape
    scales = scales.view(torch.uint8)[:rows, :half_k // 16].contiguous()
    if packed.dtype != torch.uint8 or half_k % 16:
        raise ValueError("MACaQ requires packed uint8 weights with 32-wide groups.")
    if scales.device != packed.device or scales.shape != (rows, half_k // 16):
        raise ValueError("MACaQ requires one E8M0 scale per group on the packed weight device.")
    out = torch.empty((rows, 2 * half_k), dtype=dtype, device=packed.device)
    if not out.numel():
        return out
    packed = packed.contiguous()
    vec = 1 if packed.data_ptr() % 2 else 2
    count = packed.numel()
    with torch.cuda.device(packed.device):
        _, kernel = _kernel(packed.device, out.dtype, vec)
        stream = torch.cuda.current_stream(packed.device).cuda_stream
        args = (packed.data_ptr(), scales.data_ptr(), out.data_ptr(), count)
        blocks = (count // vec + 255) // 256
        _check(driver.cuLaunchKernel(kernel, blocks, 1, 1, 256, 1, 1, 0, stream, (args, _TYPES), 0))
    return out
