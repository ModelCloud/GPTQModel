# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CUDA bias addition and selective FP64 repair from permuted GGUF storage."""

import ctypes
import functools
from pathlib import Path

import torch


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[3] / "gptqmodel_ext/gguf/bias.cu"
_TYPES = (ctypes.c_void_p,) * 8 + (ctypes.c_longlong,) * 2
_DTYPES = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}
_FORMATS = {"Q4_K": 4, "Q5_K": 5, "Q6_K": 6, "Q1_0": 1, "Q1_0_g128": 1}


@functools.cache
def supported(device):
    return (driver is not None and device.type == "cuda" and torch.version.hip is None
            and torch.cuda.get_device_capability(device)[0] >= 8)


@functools.cache
def _kernel(device, fmt, x, scale, bias, output, biased):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE, b"cutlass_gguf_bias", [
        f"-arch=sm_{major}{minor}", f"-DFORMAT={fmt}", f"-DINPUT={_DTYPES[x]}",
        f"-DSCALE={_DTYPES[scale]}", f"-DBIAS={_DTYPES[bias]}", f"-DOUTPUT={_DTYPES[output]}",
        f"-DBIASED={int(biased)}",
    ])


def layout(qtype, cache):
    fmt = _FORMATS[qtype]
    if fmt == 1:
        if cache.get("use_u32"):
            fmt = 2
            low = cache["sign_words"]
        else:
            low = cache["sign_bytes"]
    else:
        low = cache["ql" if fmt == 6 else "qs"]
    return fmt, low


def repair(qtype, dot, x, bias, cache, out, biased):
    """Consume the canonical cache and current device stream of GGUFTritonKernel."""
    rows, n = dot.shape
    fmt, low = layout(qtype, cache)
    high = cache.get("qh")
    scale = cache["scale"]
    mins = cache.get("min")
    args = (dot.data_ptr(), x.data_ptr(), low.data_ptr(), high.data_ptr() if high is not None else 0,
            scale.data_ptr(), mins.data_ptr() if mins is not None else 0,
            bias.data_ptr(), out.data_ptr(), n, x.shape[1])
    with torch.cuda.device(out.device):
        _, kernel = _kernel(out.device, fmt, x.dtype, scale.dtype, bias.dtype, out.dtype, biased)
        stream = torch.cuda.current_stream(out.device).cuda_stream
        _check(driver.cuLaunchKernel(kernel, rows, (n + 255) // 256, 1, 256, 1, 1, 0, stream, (args, _TYPES), 0))
    return out
