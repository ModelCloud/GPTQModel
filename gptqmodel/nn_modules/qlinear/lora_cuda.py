# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Rank-16 LoRA vector decode. See docs/torch-streaming-decode-dtype.md."""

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
