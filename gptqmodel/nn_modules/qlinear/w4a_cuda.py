# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""W4AFP8 input quantization and native FP8 group products.

The E4M3 MMA path needs Ada Lovelace or newer (SM 8.9+). It is shared by the
FP8 lane of every W4A policy, including the GB10 mixed recipes.
"""

from __future__ import annotations

import ctypes
import functools
from pathlib import Path

import torch

from ...utils.rocm import IS_ROCM


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_EXT = Path(__file__).resolve().parents[3] / "gptqmodel_ext"
_PACK_TYPES = (ctypes.c_void_p,) * 3 + (
    ctypes.c_int,
    ctypes.c_longlong,
    ctypes.c_longlong,
    ctypes.c_longlong,
)
_UNPACK_TYPES = (ctypes.c_void_p,) * 2 + (ctypes.c_longlong,) * 5
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@functools.cache
def _kernel(device, dtype=None, threads=None, items=None, vec=None):
    major, minor = torch.cuda.get_device_capability(device)
    flags = [f"-arch=sm_{major}{minor}"]
    if dtype is None:
        return compile_cuda(_EXT / "fp8/unpack.cu", b"cutlass_w4a_unpack", flags)
    flags.extend(["-DW4AFP8", f"-DTYPE={_DTYPES.index(dtype)}", f"-DTHREADS={threads}",
                  f"-DITEMS={items}", f"-DVEC={vec}", "--ftz=false"])
    return compile_cuda(_EXT / "qqq/activation.cu", b"cutlass_w4a_quantize", flags)


_GEMM = (ctypes.c_void_p,) * 6 + (ctypes.c_longlong,) * 3


@functools.cache
def _gemm(device, packed, scale, bias, output, aligned):
    major, minor = torch.cuda.get_device_capability(device)
    flags = [f"-arch=sm_{major}{minor}", f"-DPACKED={int(packed)}", f"-DALIGNED={int(aligned)}", f"-DSCALE={_DTYPES.index(scale)}",
             f"-DBIAS={_DTYPES.index(bias)}", f"-DOUTPUT={_DTYPES.index(output)}"]
    return compile_cuda(_EXT / "fp8/grouped.cu", b"cutlass_grouped_fp8_gemm", flags)


_ROCM_UNSUPPORTED = "W4A kernels are CUDA-only and require NVIDIA E4M3 tensor cores."


def native_fp8_gemm_error():
    if IS_ROCM:
        return RuntimeError(_ROCM_UNSUPPORTED)
    if driver is None:
        return RuntimeError("W4AFP8 GEMM requires CUDA Python bindings with NVRTC.")
    return None


def _validate_fp8_linear_input(x: torch.Tensor, weight_device: torch.device, k: int) -> None:
    if x.device.type != "cuda" or weight_device != x.device:
        raise ValueError("W4AFP8 needs activation and prepared weights on the same CUDA device.")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("W4AFP8 supports FP16 and BF16 inputs.")
    if x.shape[-1] != k or k % 128:
        raise ValueError("W4AFP8 requires K divisible by 128 and matching the weight cache.")


def fp8_linear(x: torch.Tensor, weight_e4m3: torch.Tensor, scales: torch.Tensor,
               bias: torch.Tensor | None) -> torch.Tensor:
    """Run per-token E4M3 quantization and group-aware native FP8 MMA."""
    weight_rows, n = weight_e4m3.shape
    k = weight_rows * 8 if weight_e4m3.dtype == torch.int32 else weight_rows
    _validate_fp8_linear_input(x, weight_e4m3.device, k)
    shape = x.shape[:-1] + (n,)
    rows = x.numel() // k
    if rows == 0:
        return torch.empty(shape, device=x.device, dtype=x.dtype)
    x2 = x.contiguous().reshape(rows, k)
    q, row_scale = fp8_pack(x2)
    return fp8_linear_prepacked(q, row_scale, weight_e4m3, scales, bias, x.dtype).reshape(shape)


def unpack_int4_to_e4m3(packed: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Decode packed GPTQ INT4 words into a caller-owned E4M3 buffer.

    The buffer is supplied by the caller so that this stays a bounded staging
    step owned by one forward: the module never keeps the result.
    """
    if IS_ROCM:
        raise NotImplementedError(_ROCM_UNSUPPORTED)
    if packed.device.type != "cuda":
        raise ValueError("Fused INT4 unpacking requires a CUDA tensor.")
    if out.dtype != torch.float8_e4m3fn:
        raise ValueError("Fused INT4 unpacking writes E4M3 only.")
    words, n = packed.shape
    k = words * 8
    if out.shape != (k, n):
        raise ValueError(f"E4M3 operand must be ({k}, {n}), got {tuple(out.shape)}.")
    if not k or not n:
        return out
    if packed.dtype != torch.int32 or packed.device != out.device:
        raise ValueError("Expected packed INT32 and output on the same device.")
    if driver is None or torch.cuda.get_device_capability(packed.device) < (8, 9):
        for i in range(8):
            out[i::8].copy_((((packed >> (4 * i)) & 15) - 8).float())
        return out
    with torch.cuda.device(packed.device):
        _, kernel = _kernel(packed.device)
        args = (packed.data_ptr(), out.data_ptr(), n, *packed.stride(), *out.stride())
        stream = torch.cuda.current_stream(packed.device).cuda_stream
        _check(driver.cuLaunchKernel(kernel, words, (n + 255) // 256, 1, 256, 1, 1, 0, stream, (args, _UNPACK_TYPES), 0))
    return out


def fp8_pack(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode CUDA [rows, K] with one E4M3 scale per row."""
    if IS_ROCM:
        raise NotImplementedError(_ROCM_UNSUPPORTED)
    if x.ndim != 2 or x.device.type != "cuda":
        raise ValueError("FP8 packing expects a CUDA [rows, K] tensor.")
    rows, k = x.shape
    q = torch.empty((rows, k), device=x.device, dtype=torch.float8_e4m3fn)
    row_scale = torch.empty((rows,), device=x.device, dtype=torch.float32)
    if rows and k:
        if driver is None or x.dtype not in _DTYPES or k > 32768 or torch.cuda.get_device_capability(x.device) < (8, 9):
            xf = x.float()
            scale = xf.abs().amax(-1) / 448.
            scale = torch.where(scale == 0, 1., scale)
            return (xf / scale[:, None]).clamp(-448, 448).to(q.dtype), scale
        x = x.contiguous()
        threads = 128 if k <= 2048 else 256 if k <= 8192 else 512 if k <= 16384 else 1024
        vec = 4 if k % 4 == 0 and x.data_ptr() % (4 * x.element_size()) == 0 else 1
        items = ((k + threads * vec - 1) // (threads * vec)) * vec
        with torch.cuda.device(x.device):
            _, kernel = _kernel(x.device, x.dtype, threads, items, vec)
            args = (x.data_ptr(), q.data_ptr(), row_scale.data_ptr(), k, k, 1, 0)
            stream = torch.cuda.current_stream(x.device).cuda_stream
            _check(driver.cuLaunchKernel(kernel, rows, 1, 1, threads, 1, 1, 0, stream, (args, _PACK_TYPES), 0))
    elif rows:
        row_scale.fill_(1.)
    return q, row_scale


def _validate_prepacked_fp8_input(
    q: torch.Tensor, row_scale: torch.Tensor, weight_device: torch.device, k: int,
    scales: torch.Tensor, bias: torch.Tensor | None,
) -> None:
    unsupported = native_fp8_gemm_error()
    if unsupported is not None:
        raise unsupported
    if q.dtype != torch.float8_e4m3fn or q.ndim != 2 or q.shape[1] != k:
        raise ValueError("FP8 operand has the wrong dtype or K dimension.")
    if (q.device.type != "cuda" or q.device != weight_device or
            q.device != row_scale.device or q.device != scales.device or
            (bias is not None and bias.device != q.device)):
        raise ValueError("FP8 codes, scales, weights, and bias must share one CUDA device.")
    if row_scale.shape != (q.shape[0],) or row_scale.dtype != torch.float32 or k % 128:
        raise ValueError("FP8 operand requires one FP32 scale per row and K divisible by 128.")


def fp8_linear_prepacked(q: torch.Tensor, row_scale: torch.Tensor,
                         weight_e4m3: torch.Tensor, scales: torch.Tensor,
                         bias: torch.Tensor | None, output_dtype: torch.dtype) -> torch.Tensor:
    """Consume encoded FP8 and E4M3 weights or centered GPTQ packed words."""
    weight_rows, n = weight_e4m3.shape
    packed_weight = weight_e4m3.dtype == torch.int32
    k = weight_rows * 8 if packed_weight else weight_rows
    _validate_prepacked_fp8_input(q, row_scale, weight_e4m3.device, k, scales, bias)
    rows = q.shape[0]
    output = torch.empty((rows, n), device=q.device, dtype=output_dtype)
    if not rows or not n:
        return output
    # The GEMM addresses every operand with dense row or element offsets.
    q = q.contiguous()
    if q.data_ptr() % 4:
        q = q.clone()
    row_scale = row_scale.contiguous()
    weight_e4m3 = weight_e4m3.contiguous()
    scales = scales.contiguous()
    if bias is not None:
        bias = bias.contiguous()
    if not packed_weight and weight_e4m3.dtype != torch.float8_e4m3fn:
        raise ValueError("Expected E4M3 or packed INT32 weight.")
    if scales.numel() != k // 128 * n or (bias is not None and bias.numel() != n):
        raise ValueError("FP8 group scales and bias must match the weight dimensions.")
    aligned = n % 4 == 0 and weight_e4m3.data_ptr() % 4 == 0
    with torch.cuda.device(q.device):
        _, kernel = _gemm(q.device, packed_weight, scales.dtype, torch.float32 if bias is None else bias.dtype, output_dtype, aligned)
        args = (q.data_ptr(), weight_e4m3.data_ptr(), scales.data_ptr(), row_scale.data_ptr(),
                bias.data_ptr() if bias is not None else 0, output.data_ptr(), rows, n, k)
        stream = torch.cuda.current_stream(q.device).cuda_stream
        threads = 32 if rows <= 16 else 128
        tiles = (rows + threads // 2 - 1) // (threads // 2)
        grid = ((n + 31) // 32, min(tiles, 65535), (tiles + 65534) // 65535)
        if not packed_weight and 4096 < n <= 65535 * 32 and rows > 16 and tiles <= 65535:
            grid = (tiles, grid[0], 1)
        _check(driver.cuLaunchKernel(kernel, *grid, threads, 1, 1, 0, stream, (args, _GEMM), 0))
    return output
