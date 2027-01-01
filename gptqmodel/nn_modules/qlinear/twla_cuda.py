# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Narrow rotated TWLA activations and mark rows requiring FP32 repair."""

import ctypes
import functools
from pathlib import Path

import torch


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[3] / "gptqmodel_ext/twla_feedback/narrow.cu"
_TYPES = (ctypes.c_void_p,) * 3 + (ctypes.c_longlong,) * 3
_NARROW_FALLBACK_TILE_BYTES = 8 * 1024 * 1024


@functools.cache
def _kernel(device, vec, negative):
    major, minor = torch.cuda.get_device_capability(device)
    options = [f"-arch=sm_{major}{minor}", f"-DVEC={vec}", f"-DTWLA_NEGATIVE_VIEW={int(negative)}"]
    return compile_cuda(_SOURCE, b"cutlass_twla_narrow", options)


def narrow_rotated_activations(x):
    """Return contiguous FP16 rows and a flag for overflow or nonzero underflow."""
    rows, columns = x.shape
    narrowed = torch.empty_like(x, dtype=torch.float16, memory_format=torch.contiguous_format)
    wide_rows = torch.empty(rows, dtype=torch.bool, device=x.device)
    if not rows or not columns:
        return narrowed, wide_rows.zero_()
    if driver is not None and x.is_cuda and torch.version.hip is None and x.dtype == torch.float32:
        stride, step = x.stride()
        vec = 4 if step == 1 and columns % 4 == 0 and stride % 4 == 0 and x.data_ptr() % 16 == 0 else 1
        threads = 256 if columns <= 4096 else 512 if columns <= 32768 else 1024
        args = (x.data_ptr(), narrowed.data_ptr(), wide_rows.data_ptr(), columns, stride, step)
        with torch.cuda.device(x.device):
            _, kernel = _kernel(x.device, vec, x.is_neg())
            stream = torch.cuda.current_stream(x.device).cuda_stream
            _check(driver.cuLaunchKernel(kernel, rows, 1, 1, threads, 1, 1, 0, stream, (args, _TYPES), 0))
        return narrowed, wide_rows

    # Bound boolean scratch on ROCm and installations without CUDA bindings.
    chunk_rows = max(1, _NARROW_FALLBACK_TILE_BYTES // columns)
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        source = x[start:stop]
        chunk = narrowed[start:stop]
        chunk.copy_(source)
        outside_range = torch.isinf(chunk)
        outside_range.logical_or_(chunk.eq(0).logical_and_(source.ne(0)))
        wide_rows[start:stop] = outside_range.any(dim=1)
    return narrowed, wide_rows
