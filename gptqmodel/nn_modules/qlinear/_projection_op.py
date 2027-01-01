# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Traceable GPTQ projection group. Every checkpoint operand is an explicit input."""

import ctypes
import functools
from pathlib import Path

import torch

from ._packed_cuda import driver


_SOURCE = Path(__file__).resolve().parents[3] / "gptqmodel_ext/gptq_block/projection.cu"
_TYPES = ((ctypes.c_void_p,) * 5 + (ctypes.c_int,) * 5) * 3 + (ctypes.c_void_p,) * 2 + (ctypes.c_int,) * 3


@functools.cache
def _kernel(device, dtype, small):
    from gptqmodel_torch._nvrtc import compile_cuda

    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE, b"cutlass_project_int4", [
        f"-arch=sm_{major}{minor}", f"-DBF16={int(dtype == torch.bfloat16)}", f"-DSMALL={int(small)}",
    ])


def _cuda(x, operands):
    from gptqmodel_torch._nvrtc import _check

    k = x.shape[-1]
    m = x.numel() // k
    widths = []
    args = []
    for i in range(0, len(operands), 5):
        w, z, s, g, b = operands[i:i + 5]
        width = w.shape[1]
        if (not width or width % 8 or w.shape != (k // 8, width) or g.shape != (k,)
                or g.dtype != torch.int32 or not g.is_contiguous() or not s.shape[0]
                or z.shape != (s.shape[0], width // 8) or s.shape[1] != width
                or b.shape != (width,) or not b.is_contiguous()
                or any(t.stride(1) != 1 or t.stride(0) * t.shape[0] >= 2**31 for t in (w, z, s))):
            return None
        widths.append(width)
        args.extend((w.data_ptr(), z.data_ptr(), s.data_ptr(), g.data_ptr(), b.data_ptr(),
                     width, s.shape[0], w.stride(0), z.stride(0), s.stride(0)))
    if len(widths) == 2:
        args.extend(args[-10:])
    n = sum(widths)
    if max(k * n, m * n, m * k) >= 2**31 or m > 65535 * 16:
        return None
    small = k <= 128 and m <= 256 and n <= 4096
    out = x.new_empty((m, n))
    args.extend((x.data_ptr(), out.data_ptr(), k, n, m))
    with torch.cuda.device(x.device):
        _, fn = _kernel(x.device, x.dtype, small)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        threads = 32 if small else 128
        _check(driver.cuLaunchKernel(fn, (max(widths) + 31) // 32, m if small else (m + 15) // 16,
                                     len(widths), threads, 1, 1, 0, stream, (tuple(args), _TYPES), 0))
    return out.reshape(*x.shape[:-1], n)


_lib = torch.library.Library("gptqmodel", "FRAGMENT")
_lib.define("project_int4_group(Tensor x, Tensor[] operands) -> Tensor")


@torch.library.impl(_lib, "project_int4_group", "CUDA")
def _project(x, operands):
    if (x.is_contiguous() and not x.is_neg() and driver is not None and not torch.version.hip and len(operands) in (10, 15)
            and x.dtype in (torch.float16, torch.bfloat16) and x.numel() and x.shape[-1] % 8 == 0
            and torch.cuda.get_device_capability(x.device)[0] >= 8
            and all(t.device == x.device and not t.is_neg() and t.dtype == dtype
                    for t, dtype in zip(operands, (torch.int32, torch.int32, x.dtype, torch.int32, x.dtype) * 3))):
        result = _cuda(x, operands)
        if result is not None:
            return result
    raise ValueError("Invalid native INT4 group operands")


project_int4_group = torch.ops.gptqmodel.project_int4_group.default
HAS_NATIVE_PROJECTION = driver is not None and not torch.version.hip


@torch.library.register_fake("gptqmodel::project_int4_group")
def _shape(x, operands):
    return x.new_empty((*x.shape[:-1], sum(w.shape[1] for w in operands[::5])))
