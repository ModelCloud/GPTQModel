# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""In-place AWQ clipping for dense GPU weights and per-group bounds."""

import ctypes
import functools
from pathlib import Path

import torch


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[4] / "gptqmodel_ext/awq/nvrtc/clip.cu"
_TYPES = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_longlong)
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@functools.cache
def _kernel(device, dtype, width, vec):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE, b"cutlass_awq_clip_kernel", [
        f"-arch=sm_{major}{minor}", f"-DTYPE={_DTYPES.index(dtype)}", f"-DWIDTH={width}", f"-DVEC={vec}",
    ])


def try_clip_cuda(weight: torch.Tensor, bounds: torch.Tensor) -> bool:
    """Clip in place, leaving unsupported layouts untouched for Torch."""
    if (
        driver is None or not weight.is_cuda or torch.version.hip is not None
        or weight.device != bounds.device or weight.dtype != bounds.dtype or weight.dtype not in _DTYPES
        or weight.ndim != 2 or bounds.ndim != 3 or bounds.size(2) != 1
        or not weight.is_contiguous() or not bounds.is_contiguous()
        or not weight.numel() or not bounds.numel() or weight.numel() % bounds.numel()
    ):
        return False
    width = weight.numel() // bounds.numel()
    vec = 16 // weight.element_size()
    if width % vec or weight.data_ptr() % 16:
        vec = 1
    count = weight.numel() // vec
    with torch.cuda.device(weight.device):
        _, kernel = _kernel(weight.device, weight.dtype, width, vec)
        stream = torch.cuda.current_stream(weight.device).cuda_stream
        args = (weight.data_ptr(), bounds.data_ptr(), count)
        _check(driver.cuLaunchKernel(kernel, (count + 255) // 256, 1, 1, 256, 1, 1, 0, stream, (args, _TYPES), 0))
    return True
