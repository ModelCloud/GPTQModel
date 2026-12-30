# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed GPTQ decode into the range-checked destination dtype."""

import ctypes
import functools
from pathlib import Path

import torch


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[3] / "gptqmodel_ext/gptq_block/decode.cu"
_TYPES = (ctypes.c_void_p,) * 5 + (ctypes.c_int,) * 3
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@functools.cache
def _kernel(device, scale, output, bits):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE, b"cutlass_gptq_decode", [
        f"-DBITS={bits}", f"-arch=sm_{major}{minor}", f"-DSCALE={_DTYPES.index(scale)}", f"-DOUTPUT={_DTYPES.index(output)}",
    ])


def decode(dtype, weight, scales, zeros, groups, bits):
    device = weight.device
    if (bits not in (2, 3, 4, 8) or driver is None or device.type != "cuda" or torch.version.hip or dtype not in _DTYPES
            or scales.dtype not in _DTYPES or scales.ndim != 2 or groups.ndim != 1
            or torch.cuda.get_device_capability(device)[0] < 8):
        return None
    count, cols = scales.shape
    rows = groups.numel()
    if (not rows or not cols or not count or rows % 32 or cols % 32
            or max(rows, count) * cols >= 2**31
            or weight.shape != (rows // 32 * bits, cols) or zeros.shape != (count, cols // 32 * bits)
            or any(t.dtype != torch.int32 for t in (weight, zeros, groups))
            or any(t.device != device or not t.is_contiguous() or t.is_neg()
                   for t in (weight, scales, zeros, groups))):
        return None
    out = torch.empty((rows, cols), device=device, dtype=dtype)
    with torch.cuda.device(device):
        _, fn = _kernel(device, scales.dtype, dtype, bits)
        args = (weight.data_ptr(), zeros.data_ptr(), scales.data_ptr(), groups.data_ptr(), out.data_ptr(),
                rows, cols, count)
        stream = torch.cuda.current_stream(device).cuda_stream
        blocks = rows // 32 if bits == 3 else weight.shape[0]
        _check(driver.cuLaunchKernel(fn, (cols + 127) // 128, min(blocks, 65535), 1, 128, 1, 1,
                                     0, stream, (args, _TYPES), 0))
    return out
