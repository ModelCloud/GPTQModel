# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Decode NF4 and FP4 on CUDA without retaining an expanded weight."""

import ctypes
import functools
from pathlib import Path
from typing import Optional

import torch


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[3] / "gptqmodel_ext/bitsandbytes/dequant.cu"
_OUTPUTS = (torch.float32, torch.float16, torch.bfloat16)
_ABSMAX_ARGS = (ctypes.c_void_p,) * 5 + (ctypes.c_longlong,)
_DECODE_ARGS = (ctypes.c_void_p,) * 4 + (ctypes.c_longlong,)
# Elements expanded per chunk by the portable compressed-scale fallback.
# Keeping this bounded avoids materializing a full-width INT64 index tensor
# beside the FP32 scale vector on ROCm, CPU and installations without NVRTC.
_PORTABLE_EXPAND_CHUNK = 1 << 16


@functools.cache
def _supported(device):
    return (driver is not None and device.type == "cuda" and torch.version.hip is None
            and torch.cuda.get_device_capability(device)[0] >= 8)


@functools.cache
def _kernel(device, kind, blocksize):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE, b"cutlass_bnb_decode" if kind else b"cutlass_bnb_absmax", [
        f"-arch=sm_{major}{minor}", f"-DTYPE={kind}", f"-DBS={blocksize}",
    ])


def _launch(out, kind, blocksize, args):
    with torch.cuda.device(out.device):
        _, kernel = _kernel(out.device, kind, blocksize)
        stream = torch.cuda.current_stream(out.device).cuda_stream
        tile = 1024 if kind else 256
        blocks = (out.numel() + tile - 1) // tile
        types = _DECODE_ARGS if kind else _ABSMAX_ARGS
        _check(driver.cuLaunchKernel(kernel, blocks, 1, 1, 256, 1, 1, 0, stream, (args, types), 0))


def _compressed_scale_metadata(quant_state):
    """Return the nested codebook, scales, offset and block size.

    ``compress_statistics`` stores ``absmax`` as blockwise-quantized ``uint8``;
    the nested metadata expands it to a scale tensor, never a dequantized
    weight.  Validate the nested block size before either the native CUDA or
    portable expansion reads it.
    """

    absmax = quant_state.absmax
    state2 = getattr(quant_state, "state2", None)
    if state2 is None:
        raise RuntimeError("bitsandbytes compressed absmax is missing its nested state")
    code = state2.code
    nested = state2.absmax
    blocksize = int(state2.blocksize)
    offset = quant_state.offset
    if blocksize <= 0 or nested.numel() * blocksize < absmax.numel():
        raise ValueError("Invalid bitsandbytes nested block size or scales")
    return code, nested, offset, blocksize


def _expand_absmax_portable(absmax, code, nested, blocksize, offset) -> torch.Tensor:
    """Expand compressed absmax in bounded chunks without a full index vector."""

    flat = absmax.reshape(-1)
    size = flat.numel()
    out = torch.empty(size, dtype=torch.float32, device=absmax.device)
    if size == 0:
        return out
    groups = max(1, _PORTABLE_EXPAND_CHUNK // blocksize)
    step = groups * blocksize
    for start in range(0, size, step):
        stop = min(start + step, size)
        values = code.index_select(0, flat[start:stop].long())
        first_group = start // blocksize
        full = (stop - start) // blocksize
        if full:
            values[: full * blocksize].view(full, blocksize).mul_(
                nested[first_group : first_group + full, None]
            )
        remainder = (stop - start) - full * blocksize
        if remainder:
            values[full * blocksize :].mul_(nested[first_group + full])
        values.add_(offset)
        out[start:stop] = values
    return out


def _absmax_fp32(quant_state) -> torch.Tensor:
    """Return a flat FP32 absmax vector for ``quant_state``.

    ``compress_statistics`` stores absmax as blockwise-quantized ``uint8``; the
    expansion is a scale tensor (``numel / block_size`` entries), never a
    dequantized weight, so materializing it does not violate the no-dense-cache
    rule.
    """

    absmax = quant_state.absmax
    if absmax.dtype != torch.uint8:
        return absmax.reshape(-1).float().contiguous()

    code, nested, offset, blocksize = _compressed_scale_metadata(quant_state)
    code = code.to(torch.float32)
    nested = nested.to(torch.float32).reshape(-1)
    if (
        _supported(absmax.device) and absmax.is_contiguous() and absmax.numel() > 0
        and code.is_contiguous() and code.ndim == 1 and code.numel() >= 256
        and nested.is_contiguous()
        and isinstance(offset, torch.Tensor) and offset.ndim == 0 and offset.dtype == torch.float32
        and offset.device == code.device == nested.device == absmax.device
    ):
        size = absmax.numel()
        out = torch.empty(size, dtype=torch.float32, device=absmax.device)
        _launch(out, 0, blocksize, (
            absmax.data_ptr(), code.data_ptr(), nested.data_ptr(), offset.data_ptr(), out.data_ptr(), size,
        ))
        return out

    return _expand_absmax_portable(absmax, code, nested, blocksize, offset)


def _codebook(quant_state, device) -> torch.Tensor:
    code = getattr(quant_state, "code", None)
    if code is None:
        import bitsandbytes as bnb

        code = bnb.functional.get_4bit_type(quant_state.quant_type, device="cpu")
    return code.to(device=device, dtype=torch.float32).reshape(-1).contiguous()


def dequantize_4bit(qweight: torch.Tensor, quant_state, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """Dequantize a bitsandbytes 4-bit weight in global nibble order."""

    out_features, in_features = quant_state.shape
    dtype = out_dtype or quant_state.dtype
    out = torch.empty((out_features, in_features), device=qweight.device, dtype=dtype)
    count = out.numel()
    if not count:
        return out
    packed = qweight.reshape(-1).contiguous().view(torch.uint8)
    blocksize = int(quant_state.blocksize)
    scales = _absmax_fp32(quant_state)
    table = _codebook(quant_state, qweight.device)
    if (blocksize <= 0 or packed.numel() * 2 < count or table.numel() < 16
            or scales.numel() * blocksize < count or scales.device != packed.device):
        raise ValueError("Invalid bitsandbytes packed weight, codebook or scales")
    if _supported(out.device) and dtype in _OUTPUTS and blocksize % 4 == 0:
        _launch(out, _OUTPUTS.index(dtype) + 1, blocksize, (
            packed.data_ptr(), table.data_ptr(), scales.data_ptr(), out.data_ptr(), count,
        ))
        return out

    # Bound temporary indices on ROCm, CPU and installations without NVRTC.
    flat = out.view(-1)
    for start in range(0, count, 1 << 20):
        stop = min(count, start + (1 << 20))
        data = packed[start // 2:(stop + 1) // 2]
        codes = torch.stack((data >> 4, data & 15), dim=1).flatten()[:stop - start]
        factors = scales[torch.arange(start, stop, device=out.device) // blocksize]
        flat[start:stop] = table[codes.long()] * factors
    return out
