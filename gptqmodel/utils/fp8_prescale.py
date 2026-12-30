# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native CUDA prescale for the BF16 lean FP8 path."""

import ctypes
import functools
from pathlib import Path

import torch


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = _check = None


_SOURCE = Path(__file__).resolve().parents[2] / "gptqmodel_ext/fp8/prescale.cu"
_TYPES = (ctypes.c_void_p,) * 3 + (ctypes.c_int, ctypes.c_longlong) + (ctypes.c_float,) * 3


@functools.cache
def supported(device):
    return (driver is not None and torch.version.hip is None and device.type == "cuda"
            and torch.cuda.get_device_capability(device)[0] >= 8)


@functools.cache
def _kernel(device, threads, packs, vec):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE, b"cutlass_fp8_prescale", [
        f"-arch=sm_{major}{minor}", f"-DTHREADS={threads}", f"-DPACKS={packs}", f"-DVEC={vec}",
    ])


def _layout(x):
    width = x.shape[1]
    # Eight BF16 values fill a 128-bit transaction on the widest aligned rows.
    if width == 32768 and x.stride(0) % 8 == 0 and x.data_ptr() % 16 == 0:
        return 256, 16, 8
    threads = 128 if width <= 2048 else 256 if width <= 8192 else 512 if width <= 16384 else 1024
    vec = 4 if not (width % 4 or x.stride(0) % 4 or x.data_ptr() % 8) else 1
    return threads, (width + threads * vec - 1) // (threads * vec), vec


def fp8_lean_prescale(x, *, safe_exponent, min_activation):
    """Return a contiguous BF16 operand and signed FP32 row restore factors."""
    rows, width = x.shape
    if x.dtype != torch.bfloat16 or not supported(x.device) or not 0 < width <= 32768:
        raise ValueError("Expected CUDA SM80+ BF16 rows with 1–32768 features.")
    if x.stride(1) != 1:
        x = x.contiguous()
    scaled = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    restore = torch.empty(rows, dtype=torch.float32, device=x.device)
    if rows:
        threads, packs, vec = _layout(x)
        factor = 2.0 ** (128 - safe_exponent)
        args = (x.data_ptr(), scaled.data_ptr(), restore.data_ptr(), width, x.stride(0),
                2.0**safe_exponent, factor, min_activation * factor)
        with torch.cuda.device(x.device):
            _, kernel = _kernel(x.device, threads, packs, vec)
            stream = torch.cuda.current_stream(x.device).cuda_stream
            _check(driver.cuLaunchKernel(kernel, rows, 1, 1, threads, 1, 1, 0, stream, (args, _TYPES), 0))
    return scaled, restore
