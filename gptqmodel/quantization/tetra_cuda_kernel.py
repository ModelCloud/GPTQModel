# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Fused Tetra rotation, packed decode and GEMM on CUDA."""

import ctypes
import functools
from pathlib import Path

import torch

from .tetra_codec import tetra_tables


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[2] / "gptqmodel_ext/tetra/forward.cu"
_TYPES = (ctypes.c_void_p,) * 15 + (ctypes.c_longlong,) * 3
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def tetra_cuda_supported(in_features):
    if in_features <= 0:
        return False
    # Keep the established rotation domain, including the odd-factor bound.
    m = in_features & -in_features
    chunks = in_features // m
    return chunks <= 128 and in_features <= 8192 and (chunks == 1 or m <= 1024)


@functools.cache
def _kernel_index_tensors(device):
    """Keep one compact set of immutable codec constants per device."""
    tables = tetra_tables(device)
    return (tables.prefixes.int(), tables.suffixes.int(), tables.branches.int(),
            tables.rows.int(), tables.values.float(), tables.order.int())


@functools.cache
def _kernel(device, dtype, width, bm, tile):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE, b"cutlass_tetra_forward", [
        f"-arch=sm_{major}{minor}", f"-DTYPE={_DTYPES.index(dtype)}", f"-DK={width}",
        f"-DBM={bm}", f"-DTILE={tile}",
    ])


def tetra_cuda_forward(x, codes, row_scales, gain_centroids, tail, rotation_signs, rotation_small,
                       bias, out_features):
    rows, width = x.shape
    out = x.new_empty((rows, out_features))
    if not out.numel():
        return out

    if not tetra_cuda_supported(width) or not x.is_cuda or not x.is_contiguous():
        raise ValueError("Tetra CUDA requires contiguous activation rows of supported width.")
    chunks = width // (width & -width)
    operands = (
        (codes, (out_features, width // 24, 6), torch.uint8),
        (row_scales, (out_features,), torch.float32),
        (gain_centroids, (2,), torch.float32),
        (rotation_signs, (width,), torch.float32),
        (rotation_small, (chunks, chunks), torch.float32),
    )
    if width % 24:
        operands += ((tail, (out_features, width % 24), torch.float32),)
    if bias is not None:
        operands += ((bias, (out_features,), torch.float32),)
    for tensor, shape, dtype in operands:
        if (tensor is None or tensor.shape != shape or tensor.dtype != dtype or tensor.device != x.device
                or (tensor is not bias and not tensor.is_contiguous())):
            raise ValueError(f"Tetra CUDA requires {shape} {dtype} storage on {x.device}.")

    # Bound the shared FP32 rotation buffer at 32 KiB per CTA.
    index_tensors = _kernel_index_tensors(x.device)
    bm = min(4, 8192 // width) if rows >= 16 else 1
    tile = 32
    grid = ((rows + bm - 1) // bm) * ((out_features + tile - 1) // tile)
    args = (x.data_ptr(), codes.data_ptr(), row_scales.data_ptr(), gain_centroids.data_ptr(),
            tail.data_ptr() if tail is not None else 0, rotation_signs.data_ptr(), rotation_small.data_ptr(),
            *(t.data_ptr() for t in index_tensors), bias.data_ptr() if bias is not None else 0,
            out.data_ptr(), rows, out_features, bias.stride(0) if bias is not None else 0)
    if grid >= 2**31:
        raise ValueError("Tetra CUDA launch exceeds the one-dimensional grid limit.")
    _, kernel = _kernel(x.device, x.dtype, width, bm, tile)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    _check(driver.cuLaunchKernel(kernel, grid, 1, 1, 128, 1, 1, 0, stream, (args, _TYPES), 0))
    return out
