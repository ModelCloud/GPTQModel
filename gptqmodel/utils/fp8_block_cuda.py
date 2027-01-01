# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Single-pass FP8 block decode into a forward-owned output."""

import ctypes
import functools
from contextlib import nullcontext
from pathlib import Path

import torch


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[2] / "gptqmodel_ext/fp8/block_decode.cu"
_TYPES = (ctypes.c_void_p,) * 3 + (ctypes.c_int,) + (ctypes.c_longlong,) * 4
_OUTPUTS = (torch.float32, torch.float16, torch.bfloat16)
FP8_BLOCK_FORMATS = frozenset({"float8_e4m3fn", "float8_e5m2"})


@functools.cache
def _kernel(device, e4m3, dtype, h, w, inverse, vec, negate):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE, b"cutlass_fp8_block_decode", [
        f"-arch=sm_{major}{minor}", f"-DE4M3={int(e4m3)}", f"-DOUTPUT={_OUTPUTS.index(dtype)}",
        f"-DHEIGHT={h}", f"-DWIDTH={w}", f"-DINVERSE={int(inverse)}", f"-DVEC={vec}",
        f"-DFP8_NEGATE_SCALE={int(negate)}",
    ])


def fp8_block_decode_supported(codes, scale, *, fp8_format, block_size, dtype):
    """Accept exactly divisible NVIDIA FP8 payloads with an FP32 scale grid."""
    if (driver is None or not codes.is_cuda or torch.version.hip is not None or codes.ndim != 2
            or scale.device != codes.device or scale.dtype != torch.float32 or dtype not in _OUTPUTS
            or fp8_format not in FP8_BLOCK_FORMATS or codes.dtype != getattr(torch, fp8_format)):
        return False
    rows, cols = codes.shape
    h, w = block_size
    minimum = (8, 9) if codes.dtype == torch.float8_e4m3fn else (8, 0)
    return (h > 0 and w > 0 and rows < 2**31 and cols < 2**31 and rows % h == cols % w == 0
            and scale.shape == (rows // h, cols // w)
            and torch.cuda.get_device_capability(codes.device) >= minimum)


def fp8_block_decode(codes, scale, *, block_size, inverse, dtype):
    """Scale FP8 codes in FP32, rounding once to the requested activation dtype."""
    if not fp8_block_decode_supported(
        codes, scale, fp8_format=str(codes.dtype).removeprefix("torch."), block_size=block_size, dtype=dtype,
    ):
        raise ValueError("FP8 block decode requires a supported CUDA device and exact divisible scale grid.")
    rows, cols = codes.shape
    h, w = block_size
    out = torch.empty((rows, cols), dtype=dtype, device=codes.device)
    if rows and cols:
        vec = 4 if dtype == torch.float32 else 8
        if w % vec or codes.stride(1) != 1 or codes.stride(0) % 2 or codes.data_ptr() % 2:
            vec = 1
        threads = 128
        tiles = (cols + threads * vec - 1) // (threads * vec)
        args = (codes.data_ptr(), scale.data_ptr(), out.data_ptr(), cols, *codes.stride(), *scale.stride())
        with torch.cuda.device(codes.device):
            # Multiplication and division both combine the logical signs by parity.
            negate = codes.is_neg() != scale.is_neg()
            _, kernel = _kernel(codes.device, codes.dtype == torch.float8_e4m3fn, dtype, h, w, inverse, vec, negate)
            stream = torch.cuda.current_stream(codes.device).cuda_stream
            _check(driver.cuLaunchKernel(kernel, rows, min(tiles, 65535), (tiles + 65534) // 65535,
                                         threads, 1, 1, 0, stream, (args, _TYPES), 0))
    return out


_RAW_STREAM = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_REPAIR_TYPES = (ctypes.c_void_p,) * 4 + (ctypes.c_longlong,) * 7


@functools.cache
def _repair_kernel(device, vec, double_bias):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE.with_name("block_repair.cu"), b"cutlass_fp8_block_repair",
                        [f"-arch=sm_{major}{minor}", f"-DVEC={vec}", f"-DDOUBLE_BIAS={int(double_bias)}"])


def _repair_bf16(x, decoded, out, bias):
    """Repair a BF16 GEMM in place using the contiguous BF16 decoder output."""
    m, n = out.shape
    if not m or not n:
        return out
    double_bias = bias is not None and bias.dtype == torch.float64
    if bias is not None:
        bias = (bias if double_bias else bias.float()).resolve_neg().expand(n).contiguous()
    x = x.resolve_neg()
    args = (x.data_ptr(), decoded.data_ptr(), out.data_ptr(), bias.data_ptr() if bias is not None else 0,
            m, n, x.shape[1], *x.stride(), *out.stride())
    device = x.device
    vec = 8 if not n % 8 and out.is_contiguous() and not out.data_ptr() % 16 else 1
    width = 128 * vec
    with nullcontext() if torch.cuda.current_device() == device.index else torch.cuda.device(device):
        _, kernel = _repair_kernel(device, vec, double_bias)
        stream = _RAW_STREAM(device.index) if _RAW_STREAM else torch.cuda.current_stream(device).cuda_stream
        _check(driver.cuLaunchKernel(kernel, (n + width - 1) // width, min(m, 65535), (m + 65534) // 65535,
                                     128, 1, 1, 0, stream, (args, _REPAIR_TYPES), 0))
    return out
