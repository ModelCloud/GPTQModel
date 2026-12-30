# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native W4A NVFP4 packing, decode and accumulation."""

import ctypes
import functools
from pathlib import Path

import torch

from ...utils.rocm import IS_ROCM


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[3] / "gptqmodel_ext/fp8/nvfp4.cu"
_TYPES = (torch.float32, torch.float16, torch.bfloat16)
_DECODE = (ctypes.c_void_p,) * 4 + (ctypes.c_int, ctypes.c_longlong, ctypes.c_longlong)
_ACC = (ctypes.c_void_p,) * 7 + (ctypes.c_longlong,) * 2


@functools.cache
def _kernel(device, output, scale=None, bias=None, first=False, last=False):
    major, minor = torch.cuda.get_device_capability(device)
    flags = [f"-arch=sm_{major}{minor}", "--fmad=false", f"-DOUTPUT={_TYPES.index(output)}"]
    if scale is None:
        return compile_cuda(_SOURCE, b"cutlass_nvfp4_decode", [*flags, "-DDECODE"])
    flags.extend([f"-DSCALE={_TYPES.index(scale)}", f"-DBIAS={_TYPES.index(bias)}",
                  f"-DFIRST={int(first)}", f"-DLAST={int(last)}"])
    return compile_cuda(_SOURCE, b"cutlass_nvfp4_accumulate", flags)


def nvfp4_decode(codes, scales, global_scale, width, output_dtype):
    """Decode packed E2M1 and SWIZZLE_32_4_4 scales for a nonlinear consumer."""
    if codes.ndim != 2 or codes.dtype != torch.float4_e2m1fn_x2 or codes.shape[1] * 2 != width or width % 128:
        raise ValueError("Malformed packed NVFP4 operand.")
    rows = codes.shape[0]
    padded = ((rows + 127) // 128) * 128
    if scales.dtype != torch.float8_e4m3fn or scales.shape != (width // 128, padded * 8):
        raise ValueError("Malformed NVFP4 block scales.")
    if not codes.is_cuda or scales.device != codes.device or global_scale.device != codes.device:
        raise ValueError("NVFP4 operands must share one CUDA device.")
    if global_scale.dtype != torch.float32 or global_scale.numel() != 1:
        raise ValueError("Expected one FP32 global scale.")
    if driver is None or output_dtype not in _TYPES or width // 128 > 65535:
        # Undo SWIZZLE_32_4_4 and recover one FP32 scale per sixteen codes.
        local = scales.float().reshape(width // 128, padded // 128, 2, 32, 4, 4)
        local = local.permute(1, 4, 3, 0, 2, 5).reshape(padded, width // 16)[:rows]
        raw = codes.view(torch.uint8)
        values = torch.stack((raw & 15, raw >> 4), dim=-1).reshape(rows, width // 16, 16)
        magnitude = (((0xc8643210 - 2**32) >> ((values.int() & 7) * 4)) & 15).float()
        decoded = magnitude * torch.where(values < 8, 0.5, -0.5)
        return (decoded * local[..., None] * global_scale).reshape(rows, width).to(output_dtype)
    out = torch.empty((rows, width), device=codes.device, dtype=output_dtype)
    if rows and width:
        codes = codes.contiguous()
        scales = scales.contiguous()
        with torch.cuda.device(codes.device):
            _, kernel = _kernel(codes.device, output_dtype)
            stream = torch.cuda.current_stream(codes.device).cuda_stream
            args = (codes.data_ptr(), scales.data_ptr(), global_scale.data_ptr(), out.data_ptr(), width, padded, rows)
            _check(driver.cuLaunchKernel(kernel, (rows + 3) // 4, width // 128, 1, 128, 1, 1, 0, stream, (args, _DECODE), 0))
    return out


def nvfp4_accumulate_group(both, group_scales, global_scale, bias, accumulator, output, *, first, last, token_scale=None):
    """Combine low/high INT4 planes and apply token scale and bias only at the final group."""
    rows, doubled = both.shape
    columns = doubled // 2
    if not rows or not columns:
        return
    device = both.device
    if (both.dtype != torch.float32 or accumulator.dtype != torch.float32 or global_scale.dtype != torch.float32
            or (token_scale is not None and token_scale.dtype != torch.float32)):
        raise ValueError("NVFP4 products, accumulator, global and token scales must be FP32.")
    if (not both.is_cuda or doubled % 2 or group_scales.numel() != columns or global_scale.numel() != 1
            or accumulator.numel() != rows * columns or output.numel() != rows * columns
            or (bias is not None and bias.numel() != columns) or (token_scale is not None and token_scale.numel() != rows)
            or any(t.device != device or not t.is_contiguous() for t in
                   (both, group_scales, global_scale, bias, accumulator, output, token_scale) if t is not None)):
        raise ValueError("Expected matching contiguous NVFP4 planes and scales on one CUDA device.")
    if driver is None or columns > 65535 * 256:
        total = (both[:, :columns] + 4.0 * both[:, columns:]) * group_scales.float()
        if not first:
            total += accumulator
        if last:
            total *= global_scale
            if token_scale is not None:
                total *= token_scale[:, None]
            if bias is not None:
                total += bias
            output.copy_(total)
        else:
            accumulator.copy_(total)
        return
    with torch.cuda.device(device):
        _, kernel = _kernel(device, output.dtype, group_scales.dtype, bias.dtype if bias is not None else torch.float32,
                            first, last)
        stream = torch.cuda.current_stream(device).cuda_stream
        args = (both.data_ptr(), group_scales.data_ptr(), global_scale.data_ptr(),
                token_scale.data_ptr() if token_scale is not None else 0, bias.data_ptr() if bias is not None else 0,
                accumulator.data_ptr(), output.data_ptr(), columns, rows)
        grid = ((columns + 255) // 256, min(rows, 65535), (rows + 65534) // 65535)
        _check(driver.cuLaunchKernel(kernel, *grid, 256, 1, 1, 0, stream, (args, _ACC), 0))


_PACK = (ctypes.c_void_p,) * 4 + (ctypes.c_longlong,) * 3
_RECIPES = {"nvidia": 0, "nvidia_headroom": 0, "four_six": 1, "least_squares": 2,
            "least_squares_headroom": 2, "least_squares_grid": 3}


@functools.cache
def _pack_kernel(device, dtype, recipe):
    major, minor = torch.cuda.get_device_capability(device)
    flags = [f"-arch=sm_{major}{minor}", "--fmad=false", f"-DTYPE={_TYPES.index(dtype)}", f"-DRECIPE={recipe}"]
    return compile_cuda(_SOURCE.with_name("nvfp4_pack.cu"), b"cutlass_nvfp4_pack", flags)


def nvfp4_pack_and_swizzle(x, global_scale, *, recipe="least_squares"):
    """Encode E2M1 pairs with one swizzled E4M3 scale per sixteen inputs."""
    from ...quantization.activation_floatx import normalize_nvfp4_recipe

    if IS_ROCM:
        raise NotImplementedError("NVFP4 activation packing is CUDA-only.")
    recipe = normalize_nvfp4_recipe(recipe)
    if x.ndim != 2 or x.shape[1] % 128 or not x.is_cuda:
        raise ValueError("NVFP4 packing expects CUDA [tokens, K] with K divisible by 128.")
    if global_scale.device != x.device or global_scale.numel() != 1 or global_scale.dtype != torch.float32:
        raise ValueError("Expected one FP32 global scale on the activation device.")
    if recipe not in _RECIPES:
        raise ValueError(f"Unsupported NVFP4 scale recipe: {recipe}.")
    mode = _RECIPES[recipe]
    rows, width = x.shape
    padded = (rows + 127) // 128 * 128
    if driver is None and rows and width:
        from .w4a_nvfp4 import _swizzle_scales, nvfp4_input

        packed, local = nvfp4_input(x, global_scale, recipe=recipe)
        return packed, torch.stack([_swizzle_scales(local[:, i:i + 8]) for i in range(0, width // 16, 8)])
    packed = torch.empty((rows, width // 2), device=x.device, dtype=torch.uint8)
    fill = rows <= 16 and width >= (1024 if mode >= 2 else 4096)
    scales = (torch.zeros if fill else torch.empty)((width // 128, padded * 8), device=x.device, dtype=torch.float8_e4m3fn)
    if rows and width:
        x = x.contiguous()
        with torch.cuda.device(x.device):
            _, kernel = _pack_kernel(x.device, x.dtype, mode)
            stream = torch.cuda.current_stream(x.device).cuda_stream
            args = (x.data_ptr(), global_scale.data_ptr(), packed.data_ptr(), scales.data_ptr(), rows, width, padded)
            count = rows if fill else padded
            grid = (width // 128, min(count, 65535), (count + 65534) // 65535)
            _check(driver.cuLaunchKernel(kernel, *grid, 128, 1, 1, 0, stream, (args, _PACK), 0))
    return packed.view(torch.float4_e2m1fn_x2), scales
