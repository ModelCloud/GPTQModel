# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""QQQ checkpoint repacking and activation quantization with FP32 scales.

The CUDA kernel reads contiguous rows and strided views directly from the
caller's storage, so a padded-row, column-strided or higher-rank strided
activation does not need an input-sized contiguous copy.  Codes are always
returned contiguous.
"""

import ctypes
import functools
import itertools
import threading
from pathlib import Path

import torch

from ...quantization.qqq_activation import QQQ_ACTIVATION_DTYPES, qqq_activation_quantize


try:
    from cuda.bindings import driver

    from gptqmodel_torch._nvrtc import _check, compile_cuda
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[3] / "gptqmodel_ext" / "qqq" / "activation.cu"
_LOCK = threading.Lock()
_TYPES = (ctypes.c_void_p,) * 3 + (
    ctypes.c_int,
    ctypes.c_longlong,
    ctypes.c_longlong,
    ctypes.c_longlong,
)
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@functools.cache
def _kernel(device, dtype, threads, items, vec):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE, b"cutlass_qqq_quantize", [
        f"-arch=sm_{major}{minor}", f"-DTYPE={_DTYPES.index(dtype)}",
        f"-DTHREADS={threads}", f"-DITEMS={items}", f"-DVEC={vec}", "--ftz=false",
    ])


@functools.cache
def _supported(device):
    return torch.cuda.get_device_capability(device)[0] >= 8


def _row_layout(x: torch.Tensor):
    """Collapse a tensor's axes into rows, an outer grid axis and leftover axes.

    Leading axes whose stride continues the row stride join the row count.
    The remaining leading axes collapse into one outer axis when their strides
    are linear in row-major order; any axes left over are returned as a count
    to loop over.  A strided higher-rank view is therefore expressible as a
    two-dimensional kernel grid without copying the input.
    """

    if x.ndim == 1:
        return 1, 0, x.stride(-1), 0, 1, 0
    rows = x.size(-2)
    row_stride = x.stride(-2)
    axis = x.ndim - 3
    while axis >= 0 and x.stride(axis) == row_stride * rows:
        rows *= x.size(axis)
        axis -= 1
    if axis >= 0:
        outer_stride = x.stride(axis)
        outer_count = x.size(axis)
        axis -= 1
        while axis >= 0 and x.stride(axis) == outer_stride * outer_count:
            outer_count *= x.size(axis)
            axis -= 1
    else:
        outer_stride = 0
        outer_count = 1
    return rows, row_stride, x.stride(-1), outer_stride, outer_count, axis + 1


def dynamic_quant(x):
    if (driver is None or not x.is_cuda or torch.version.hip is not None
            or x.dtype not in QQQ_ACTIVATION_DTYPES or not x.ndim or not 0 < x.size(-1) <= 32768
            or x.numel() // x.size(-1) >= 2**31 or not _supported(x.device)):
        return qqq_activation_quantize(x)
    width = x.size(-1)
    rows_total = x.numel() // width
    if x.is_contiguous():
        row_stride = width
        col_stride = 1
        rows = rows_total
        outer_stride = 0
        outer_count = 1
        leftover_dims = 0
    else:
        rows, row_stride, col_stride, outer_stride, outer_count, leftover_dims = _row_layout(x)
    # Codes are always contiguous for the downstream GEMM; only the input may
    # be a strided view.
    codes = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    scales = torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32)
    leftovers = x.shape[:leftover_dims]
    leftover_count = 1
    for size in leftovers:
        leftover_count *= size
    if rows_total and rows and outer_count and leftover_count:
        threads = 128 if width <= 2048 else 256 if width <= 8192 else 512 if width <= 16384 else 1024
        # Both the base and every row must support an aligned vector load.
        vec = 4 if (
            width % 4 == 0
            and col_stride == 1
            and row_stride % 4 == 0
            and outer_stride % 4 == 0
            and all(x.stride(axis) % 4 == 0 for axis in range(leftover_dims))
            and x.data_ptr() % (4 * x.element_size()) == 0
        ) else 1
        items = ((width + threads * vec - 1) // (threads * vec)) * vec
        with torch.cuda.device(x.device):
            with _LOCK:
                _, kernel = _kernel(x.device, x.dtype, threads, items, vec)
            stream = torch.cuda.current_stream(x.device).cuda_stream
            leftover_strides = [0] * leftover_dims
            stride = 1
            for axis in range(leftover_dims - 1, -1, -1):
                leftover_strides[axis] = stride
                stride *= leftovers[axis]
            for combo in itertools.product(*(range(size) for size in leftovers)):
                flat_left = sum(
                    index * stride for index, stride in zip(combo, leftover_strides)
                )
                source = x[combo] if leftover_dims else x
                base_rows = flat_left * outer_count * rows
                for outer_start in range(0, outer_count, 65535):
                    chunk = min(65535, outer_count - outer_start)
                    row_base = base_rows + outer_start * rows
                    args = (
                        source.data_ptr() + outer_start * outer_stride * x.element_size(),
                        codes.data_ptr() + row_base * width,
                        scales.data_ptr() + row_base * 4,
                        width,
                        row_stride,
                        col_stride,
                        outer_stride,
                    )
                    _check(driver.cuLaunchKernel(
                        kernel, rows, chunk, 1, threads, 1, 1, 0, stream, (args, _TYPES), 0
                    ))
    return codes, scales


_REPACK_TYPES = (ctypes.c_void_p,) * 2 + (ctypes.c_longlong,) * 3 + (ctypes.c_int,) * 2


@functools.cache
def _repack_kernel(device):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE.with_name("repack.cu"), b"cutlass_qqq_repack", [f"-arch=sm_{major}{minor}"])


def repack_weight(checkpoint, grouped):
    """Reorder QQQ INT4 checkpoint tiles without copying a permutation to CUDA."""
    if not checkpoint.is_cuda or torch.version.hip is not None or driver is None:
        raise RuntimeError("QQQ native repacking requires NVIDIA CUDA bindings.")
    rows, columns = checkpoint.shape
    if checkpoint.dtype is not torch.int32 or columns % 128:
        raise ValueError("QQQ repacking requires complete INT32 checkpoint tiles.")
    packed = checkpoint.new_empty((rows * 2, columns // 2))
    tiles = checkpoint.numel() // 128
    if tiles:
        args = (checkpoint.data_ptr(), packed.data_ptr(), tiles, *checkpoint.stride(), columns // 128, int(grouped))
        with torch.cuda.device(checkpoint.device):
            _, kernel = _repack_kernel(checkpoint.device)
            stream = torch.cuda.current_stream(checkpoint.device).cuda_stream
            _check(driver.cuLaunchKernel(kernel, (tiles + 3) // 4, 1, 1, 256, 1, 1, 0, stream, (args, _REPACK_TYPES), 0))
    return packed
