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
# 15 device pointers (x, codes, scales, gains, tail, signs, small, prefixes,
# suffixes, branches, ranks, values, order, bias, out), five 64-bit scalars
# (rows, cols, bias stride, activation row/column strides) and one layout
# struct holding the compressed non-viewable leading sizes and strides.
_MAX_LEADING_DIMS = 16


class _RowLayout(ctypes.Structure):
    _fields_ = (
        ("dims", ctypes.c_longlong * _MAX_LEADING_DIMS),
        ("strides", ctypes.c_longlong * _MAX_LEADING_DIMS),
        ("ndims", ctypes.c_int),
        ("negative_input", ctypes.c_bool),
        ("negative_bias", ctypes.c_bool),
    )


_TYPES = (ctypes.c_void_p,) * 15 + (ctypes.c_longlong,) * 5 + (None,)
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_CONTIGUOUS = 0
_STRIDED_ROWS = 1
_ROW_STRIDES = 2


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
    return (
        tables.prefixes.int(),
        tables.suffixes.int(),
        tables.branches.int(),
        tables.rows.int(),
        tables.values.float(),
        tables.order.int(),
    )


@functools.cache
def _kernel(device, dtype, width, bm, tile, mode):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(
        _SOURCE,
        b"cutlass_tetra_forward",
        [
            f"-arch=sm_{major}{minor}",
            f"-DTYPE={_DTYPES.index(dtype)}",
            f"-DK={width}",
            f"-DBM={bm}",
            f"-DTILE={tile}",
            f"-DMODE={mode}",
        ],
    )


def _layout(x: torch.Tensor, width: int):
    """Return ``(x, mode, stride_row, stride_col, dims, strides)`` for a launch.

    Contiguous activations keep the flat kernel.  A 2-D strided view is read
    with its row and column strides.  Otherwise the non-viewable leading
    dimensions are compressed (size-one dimensions dropped and contiguous runs
    merged) and passed inner-first in a fixed scalar layout, so the kernel
    resolves each row's storage offset without a staging copy.  Only a layout
    with more than ``_MAX_LEADING_DIMS`` effective leading dimensions keeps a
    contiguous staging copy.
    """

    if x.is_contiguous():
        return x, _CONTIGUOUS, width, 1, (), ()
    stride_col = x.stride(-1)
    dims = []
    strides = []
    for dim, stride in zip(reversed(x.shape[:-1]), reversed(x.stride()[:-1])):
        if dim == 1:
            continue
        # Adjacent dimensions collapse when the outer stride is the inner
        # stride times the inner size.
        if dims and stride == strides[-1] * dims[-1]:
            dims[-1] *= dim
        else:
            dims.append(dim)
            strides.append(stride)
    if len(dims) <= 1:
        stride_row = strides[0] if strides else 0
        return x, _STRIDED_ROWS, stride_row, stride_col, (), ()
    if len(dims) > _MAX_LEADING_DIMS:
        staged = x.reshape(-1, width).contiguous()
        return staged, _CONTIGUOUS, width, 1, (), ()
    return x, _ROW_STRIDES, 0, stride_col, tuple(dims), tuple(strides)


def tetra_cuda_forward(x, codes, row_scales, gain_centroids, tail, rotation_signs, rotation_small, bias, out_features):
    if x.dim() == 0 or not tetra_cuda_supported(x.shape[-1]) or not x.is_cuda:
        raise ValueError("Tetra CUDA requires activation rows of supported width on a CUDA device.")
    width = x.shape[-1]
    rows = x.numel() // width
    out = x.new_empty((rows, out_features))
    if not out.numel():
        return out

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
        if (
            tensor is None
            or tensor.shape != shape
            or tensor.dtype != dtype
            or tensor.device != x.device
            or (tensor is not bias and not tensor.is_contiguous())
        ):
            raise ValueError(f"Tetra CUDA requires {shape} {dtype} storage on {x.device}.")

    # Bound the shared FP32 rotation buffer at 32 KiB per CTA.
    index_tensors = _kernel_index_tensors(x.device)
    bm = min(4, 8192 // width) if rows >= 16 else 1
    tile = 32
    grid = ((rows + bm - 1) // bm) * ((out_features + tile - 1) // tile)
    if grid >= 2**31:
        raise ValueError("Tetra CUDA launch exceeds the one-dimensional grid limit.")

    source, mode, stride_row, stride_col, dims, strides = _layout(x, width)
    layout = _RowLayout()
    layout.ndims = len(dims)
    layout.negative_input = source.is_neg()
    layout.negative_bias = bias is not None and bias.is_neg()
    for index, (dim, stride) in enumerate(zip(dims, strides)):
        layout.dims[index] = dim
        layout.strides[index] = stride
    args = (
        source.data_ptr(),
        codes.data_ptr(),
        row_scales.data_ptr(),
        gain_centroids.data_ptr(),
        tail.data_ptr() if tail is not None else 0,
        rotation_signs.data_ptr(),
        rotation_small.data_ptr(),
        *(t.data_ptr() for t in index_tensors),
        bias.data_ptr() if bias is not None else 0,
        out.data_ptr(),
        rows,
        out_features,
        bias.stride(0) if bias is not None else 0,
        stride_row,
        stride_col,
        layout,
    )
    _, kernel = _kernel(source.device, x.dtype, width, bm, tile, mode)
    stream = torch.cuda.current_stream(source.device).cuda_stream
    _check(driver.cuLaunchKernel(kernel, grid, 1, 1, 128, 1, 1, 0, stream, (args, _TYPES), 0))
    return out
