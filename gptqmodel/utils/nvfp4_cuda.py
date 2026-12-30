# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NVFP4 tensor-core GEMMs, wide reductions and in-place range recovery on NVIDIA GPUs."""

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
def _kernel(device, dtype, bias, clamp, repair, gemm=False):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE, b"cutlass_nvfp4_mma" if gemm else b"cutlass_nvfp4_wide", [
        f"-arch=sm_{major}{minor}", f"-DINPUT={_DTYPES.index(dtype)}", f"-DBIAS={bias}",
        f"-DCLAMP={int(clamp)}", f"-DREPAIR={int(repair)}", f"-DGEMM={int(gemm)}",
    ])


def gemm_supported(device):
    return supported(device) and torch.cuda.get_device_capability(device) >= (8, 9)


def wide(x, packed, scales, global_scale, bias, out, *, repair, clamp):
    """Consume packed nibbles in column order, retaining each partial sum in FP64."""
    linear(x, packed, scales, global_scale, bias, out, repair=repair, clamp=clamp, gemm=False)


def linear(x, packed, scales, global_scale, bias, out, *, repair, clamp, gemm):
    """Launch a tensor-core GEMM or a wide reduction with FP64 accumulation."""
    rows, k = x.shape
    n = packed.shape[0]
    if gemm and (repair or x.dtype not in (torch.float16, torch.bfloat16)
                 or (bias is not None and bias.dtype == torch.float64)):
        raise ValueError("NVFP4 MMA requires half precision inputs and at most FP32 bias.")
    if (x.dtype not in _DTYPES or not x.is_contiguous() or not out.is_contiguous()
            or packed.shape != (n, k // 2) or k % 16 or not packed.is_contiguous()
            or packed.dtype != torch.uint8 or scales.dtype != torch.uint8
            or scales.ndim != 2 or scales.shape[0] != n or scales.shape[1] < k // 16 or scales.stride(1) != 1
            or global_scale.numel() != 1 or global_scale.dtype != torch.float32
            or out.shape != (rows, n) or out.dtype != (torch.float32 if repair else x.dtype)
            or not (x.device == out.device == packed.device == scales.device == global_scale.device)
            or (bias is not None and (bias.device != x.device or bias.shape != (n,)))):
        raise ValueError("Invalid NVFP4 operands.")
    if not rows or not n:
        return
    if bias is not None and bias.dtype != torch.float64:
        bias = bias.float()
    bias_type = 0 if bias is None else 2 if bias.dtype == torch.float64 else 1
    if gemm:
        if x.data_ptr() % 4:
            x = x.clone()
        if bias is not None:
            bias = bias.contiguous()
    args = (x.data_ptr(), packed.data_ptr(), scales.data_ptr(), global_scale.data_ptr(),
            bias.data_ptr() if bias is not None else 0, out.data_ptr(), n, k, scales.stride(0),
            rows if gemm else bias.stride(0) if bias is not None else 0)
    with torch.cuda.device(x.device):
        _, kernel = _kernel(x.device, x.dtype, bias_type, clamp, repair, gemm)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        threads = 32 if gemm else 64
        if gemm:
            rows = (rows + 15) // 16
        columns = 16 if gemm else threads
        blocks = (n + columns - 1) // columns
        _check(driver.cuLaunchKernel(kernel, rows, min(blocks, 65535), (blocks + 65534) // 65535,
                                     threads, 1, 1, 0, stream, (args, _TYPES), 0))
