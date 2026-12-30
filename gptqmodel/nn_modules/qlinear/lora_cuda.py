# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Rank-16 LoRA inference. See docs/torch-streaming-decode-dtype.md."""

import ctypes
import functools
from pathlib import Path

import torch


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[3] / "gptqmodel_ext/lora/rank16.cu"
_PROJECT = (ctypes.c_void_p,) * 3 + (ctypes.c_int,)
_ADD = (ctypes.c_void_p,) * 4


@functools.cache
def _kernel(device, project):
    major, minor = torch.cuda.get_device_capability(device)
    symbol = b"cutlass_lora_project" if project else b"cutlass_lora_add"
    return compile_cuda(_SOURCE, symbol, [f"-arch=sm_{major}{minor}", f"-DPROJECT={int(project)}"])


def lora16_decode(x, base, adapter):
    """Return None unless the whole vector fits the tuned decode launch."""
    a, b = adapter.lora_A, adapter.lora_B
    if not (
        x.is_cuda and a is not None and b is not None
        and x.shape == (1, 4096) and base.numel() == 4096 and base.shape[-1] == 4096
        and a.shape == (4096, 16) and b.shape == (16, 4096)
        and x.dtype == a.dtype == b.dtype == torch.float16 and base.dtype == torch.float32
        and x.device == base.device == a.device == b.device
        and x.is_contiguous() and base.is_contiguous() and b.is_contiguous()
        and a.stride() in ((16, 1), (1, 4096))
        and adapter._lora_scale_folded and not torch.is_grad_enabled()
    ):
        return None
    adapter._align_forward_dtype(x)
    if driver is None or torch.version.hip is not None:
        with torch.autocast("cuda", enabled=False):
            return (base + (x.float() @ a.float()) @ b.float()).view_as(base).half()
    with torch.cuda.device(x.device):
        projection = base.new_empty(16, dtype=torch.float64)
        out = x.new_empty(base.shape)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        _, kernel = _kernel(x.device, True)
        args = (x.data_ptr(), a.data_ptr(), projection.data_ptr(), a.stride(0))
        _check(driver.cuLaunchKernel(kernel, 16, 1, 1, 256, 1, 1, 0, stream, (args, _PROJECT), 0))
        _, kernel = _kernel(x.device, False)
        args = (base.data_ptr(), projection.data_ptr(), b.data_ptr(), out.data_ptr())
        _check(driver.cuLaunchKernel(kernel, 64, 1, 1, 64, 1, 1, 0, stream, (args, _ADD), 0))
        return out

_TILE = _ADD + (ctypes.c_int, ctypes.c_int)


@functools.cache
def _tile_kernel(device, height, vec):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE.with_name("prefill.cu"), b"cutlass_lora_tile", [
        f"-arch=sm_{major}{minor}", f"-DROWS={height}", f"-DVEC={vec}",
    ])


def lora16_into(base, projection, b, out):
    """Finish one whole tile, using the parent column pitch for B and output."""
    rows, cols = base.shape
    if not (
        rows and cols and rows % 32 == cols % 64 == 0
        and base.is_cuda and base.device == projection.device == b.device == out.device
        and base.dtype == projection.dtype == torch.float32
        and out.dtype == b.dtype == torch.float16
        and base.is_contiguous() and projection.is_contiguous()
        and projection.shape == (rows, 16) and b.shape == (16, cols)
        and out.shape == base.shape and b.stride() == out.stride()
        and out.stride(1) == 1 and out.stride(0) >= cols
        and rows * out.stride(0) < 2**31
        and not torch.is_grad_enabled()
    ):
        raise ValueError("Invalid rank-16 LoRA inference tile")
    height = 2 if cols > 2048 else 8
    if driver is None or torch.version.hip is not None or rows // height > 65535:
        # Keep fallback scratch bounded even for inputs beyond CUDA grid.y.
        with torch.autocast("cuda", enabled=False):
            weights = b.float()
            step = max(1, (1 << 20) // cols)
            for start in range(0, rows, step):
                block = slice(start, start + step)
                out[block].copy_(torch.addmm(base[block], projection[block], weights))
        return
    pitch = out.stride(0)
    args = (base.data_ptr(), projection.data_ptr(), b.data_ptr(), out.data_ptr(), cols, pitch)
    aligned = not (args[0] % 16 or args[2] % 8 or args[3] % 8 or pitch % 4)
    vec = 4 if aligned and cols % 256 == 0 else 1
    with torch.cuda.device(base.device):
        _, kernel = _tile_kernel(base.device, height, vec)
        stream = torch.cuda.current_stream(base.device).cuda_stream
        _check(driver.cuLaunchKernel(kernel, cols // (64 * vec), rows // height, 1,
                                     64, 1, 1, 0, stream, (args, _TILE), 0))
