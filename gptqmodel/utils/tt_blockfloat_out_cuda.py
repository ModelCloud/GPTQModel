# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Tenstorrent out-axis projections on NVIDIA CUDA."""

import ctypes
import functools
from pathlib import Path

import torch

from . import tt_blockfloat_cuda


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[2] / "gptqmodel_ext/tt_blockfloat_cuda/out_axis.cu"
_TYPES = (ctypes.c_void_p,) * 4 + (ctypes.c_longlong,) * 4 + (ctypes.c_int,) * 2
_SUM_TYPES = (ctypes.c_void_p,) * 3 + (ctypes.c_longlong,) * 2 + (ctypes.c_int,)
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@functools.cache
def _kernels(device, dtype, bits, rows):
    major, minor = torch.cuda.get_device_capability(device)
    module, fn = compile_cuda(_SOURCE, b"cutlass_tt_out_axis", [
        f"-arch=sm_{major}{minor}", f"-DTYPE={_DTYPES.index(dtype)}", f"-DBITS={bits}",
        f"-DROWS={rows}", "--ftz=false",
    ])
    return module, fn, _check(driver.cuModuleGetFunction(module, b"cutlass_tt_out_axis_sum"))


def linear_out_axis(
    x: torch.Tensor,
    codes: torch.Tensor,
    exponents: torch.Tensor,
    bits: int,
    bias: torch.Tensor | None,
) -> torch.Tensor | None:
    """Run a packed out-axis projection, or return ``None`` for the Torch path."""

    if torch.compiler.is_compiling() or x.device.type != "cuda" or not tt_blockfloat_cuda.supported(x.device):
        return None
    if bits not in (4, 8) or x.dtype not in _DTYPES:
        return None
    if torch.is_grad_enabled() and (x.requires_grad or (bias is not None and bias.requires_grad)):
        return None
    if codes.device != x.device or exponents.device != x.device or (bias is not None and bias.device != x.device):
        return None
    if codes.dtype != torch.uint8 or exponents.dtype != torch.int8:
        return None
    if not codes.is_contiguous() or not exponents.is_contiguous() or exponents.ndim != 2:
        return None

    k, groups = exponents.shape
    n = groups * tt_blockfloat_cuda.BLOCKFLOAT_BLOCK
    if x.shape[-1] != k or codes.numel() != k * n * bits // 8 or not x.numel() or not n:
        return None
    if bias is not None and bias.shape != (n,):
        return None
    lead = x.shape[:-1]
    x = x.reshape(-1, k)
    m = x.shape[0]
    gemv = driver is not None and m <= 4 and k <= 8192
    tiles_n = (n + 63) // 64
    if gemv:
        splits = (k + 127) // 128
    else:
        from . import tt_blockfloat_triton as backend

        if backend.triton is None or tiles_n > 65535:
            return None
        tiles_m = (m + 15) // 16
        # Without NVRTC the existing unsplit GEMM still consumes packed weights.
        splits = 4 if driver is not None and tiles_m * tiles_n < 128 and k >= 512 else 1
    if bias is not None:
        bias = bias.resolve_neg()
    bs = bias.stride(0) if bias is not None else 0
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    partial = torch.empty((m, splits, n), device=x.device, dtype=torch.float32) if gemv or splits > 1 else out
    with torch.cuda.device(x.device):
        if partial is not out:
            _, fn, finish = _kernels(x.device, x.dtype, bits, m if gemv else 1)
            stream = torch.cuda.current_stream(x.device).cuda_stream
        if gemv:
            args = (x.data_ptr(), codes.data_ptr(), exponents.data_ptr(), partial.data_ptr(),
                    k, n, *x.stride(), splits, int(x.is_neg()))
            _check(driver.cuLaunchKernel(fn, tiles_n, splits, 1, 256, 1, 1, 0, stream, (args, _TYPES), 0))
        else:
            backend._gemm[(tiles_m, tiles_n, splits)](
                x, codes, exponents, bias, partial, m, k, n, splits, *x.stride(), bs,
                bits, bias is not None and splits == 1, 16, 32, 64, bool(x.is_neg()),
            )
        if partial is not out:
            if bias is not None:
                bias = bias.float()
            args = (partial.data_ptr(), bias.data_ptr() if bias is not None else 0, out.data_ptr(),
                    n, bias.stride(0) if bias is not None else 0, splits)
            _check(driver.cuLaunchKernel(finish, (n + 127) // 128, m, 1, 128, 1, 1, 0, stream, (args, _SUM_TYPES), 0))
    return out.reshape(*lead, n)
