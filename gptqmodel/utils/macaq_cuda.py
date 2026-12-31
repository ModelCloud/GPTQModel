# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MACaQ CUDA activation packing, fused rotation and weight decoding."""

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


_QUANT_TYPES = (ctypes.c_void_p,) * 5 + (ctypes.c_longlong,) * 2 + (ctypes.c_int,)


@functools.cache
def _quant_kernel(device, dtype, scale, bh, rne, rounded, vector):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE.with_name("quant.cu"), b"cutlass_macaq_quant", [
        f"-arch=sm_{major}{minor}", f"-DTYPE={_DTYPES.index(dtype)}",
        f"-DSCALE={_DTYPES.index(scale) if scale is not None else -1}",
        f"-DBH={_DTYPES.index(bh) if bh is not None else -1}", f"-DROTATE={int(bh is not None)}",
        f"-DVECTOR={int(vector)}", f"-DRNE={int(rne)}", f"-DROUND={int(rounded)}", "--ftz=false",
    ])


def use_direct_packer(x: torch.Tensor, pre_scale: torch.Tensor | None) -> bool:
    """GB10 crossover for the direct FP32 multiply and BF16 round before packing."""
    return (
        not torch.compiler.is_compiling()
        and (pre_scale is None or x.numel() >= 2 * 1024**2)
        and x.dtype in _DTYPES
        and supported(x.device, torch.bfloat16)
    )


def quantize(x, packed, scales, rounding, round_bf16=False, pre_scale=None, bh=None):
    """Pack contiguous output buffers, optionally rotating 32-wide activation groups."""
    if not x.numel():
        return
    if bh is not None:
        if bh.device != x.device or bh.shape != (32, 32):
            raise ValueError("MACaQ expects a 32x32 rotation on the activation device.")
        bh = bh.contiguous()
    if pre_scale is not None:
        if pre_scale.device != x.device or pre_scale.numel() != x.shape[1]:
            raise ValueError("MACaQ expects one pre-scale per activation column on the activation device.")
        pre_scale = pre_scale.contiguous()
    with torch.cuda.device(x.device):
        _, kernel = _quant_kernel(
            x.device, x.dtype, pre_scale.dtype if pre_scale is not None else None,
            bh.dtype if bh is not None else None, rounding == "rne", round_bf16 or bh is not None,
            bh is None and x.data_ptr() % 16 == 0 and x.stride(0) * x.element_size() % 16 == 0,
        )
        args = (
            x.data_ptr(), pre_scale.data_ptr() if pre_scale is not None else 0,
            bh.data_ptr() if bh is not None else 0, packed.data_ptr(), scales.data_ptr(),
            x.stride(0), scales.numel(), x.shape[1] // 32,
        )
        groups = 64 if bh is not None else 32
        blocks = (scales.numel() + groups - 1) // groups
        stream = torch.cuda.current_stream(x.device).cuda_stream
        _check(driver.cuLaunchKernel(kernel, blocks, 1, 1, 128, 1, 1, 0, stream, (args, _QUANT_TYPES), 0))
