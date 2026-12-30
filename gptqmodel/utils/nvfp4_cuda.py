# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 wide reductions and in-place range recovery on NVIDIA GPUs."""

import ctypes
import functools
from pathlib import Path

import torch


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[2] / "gptqmodel_ext/fp8/nvfp4_wide.cu"
_TYPES = (ctypes.c_void_p,) * 6 + (ctypes.c_longlong,) * 4
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@functools.cache
def supported(device):
    return (driver is not None and torch.version.hip is None and device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] >= 8)


@functools.cache
def _kernel(device, dtype, bias, clamp, repair):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE, b"cutlass_nvfp4_wide", [
        f"-arch=sm_{major}{minor}", f"-DINPUT={_DTYPES.index(dtype)}", f"-DBIAS={bias}",
        f"-DCLAMP={int(clamp)}", f"-DREPAIR={int(repair)}",
    ])


def wide(x, packed, scales, global_scale, bias, out, *, repair, clamp):
    """Consume packed nibbles in column order, retaining each partial sum in FP64."""
    rows, k = x.shape
    n = packed.shape[0]
    if (x.dtype not in _DTYPES or not x.is_contiguous() or not out.is_contiguous()
            or packed.shape != (n, k // 2) or k % 16 or not packed.is_contiguous()
            or packed.dtype != torch.uint8 or scales.dtype != torch.uint8
            or scales.ndim != 2 or scales.shape[0] != n or scales.shape[1] < k // 16 or scales.stride(1) != 1
            or global_scale.numel() != 1 or global_scale.dtype != torch.float32
            or out.shape != (rows, n) or out.dtype != (torch.float32 if repair else x.dtype)
            or not (x.device == out.device == packed.device == scales.device == global_scale.device)
            or (bias is not None and (bias.device != x.device or bias.shape != (n,)))):
        raise ValueError("Invalid NVFP4 wide reduction operands.")
    if not rows or not n:
        return
    if bias is not None and bias.dtype != torch.float64:
        bias = bias.float()
    bias_type = 0 if bias is None else 2 if bias.dtype == torch.float64 else 1
    args = (x.data_ptr(), packed.data_ptr(), scales.data_ptr(), global_scale.data_ptr(),
            bias.data_ptr() if bias is not None else 0, out.data_ptr(), n, k, scales.stride(0),
            bias.stride(0) if bias is not None else 0)
    with torch.cuda.device(x.device):
        _, kernel = _kernel(x.device, x.dtype, bias_type, clamp, repair)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        blocks = (n + 63) // 64
        _check(driver.cuLaunchKernel(kernel, rows, min(blocks, 65535), (blocks + 65534) // 65535,
                                     64, 1, 1, 0, stream, (args, _TYPES), 0))
