# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Paro AWQ CUDA dequantization with direct column-tile output."""

import ctypes
import functools
import importlib.util
from pathlib import Path

import torch


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


SUPPORTED_GROUP_SIZES = (-1, 32, 64, 128)
_SOURCE = Path(__file__).resolve().parents[4] / "gptqmodel_ext/paro/dequant.cu"
_TYPES = (ctypes.c_void_p,) * 4 + (ctypes.c_int,) * 5
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@functools.cache
def _kernel(device, scale, out, align, rows, neg_weight, neg_scales, neg_zeros):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE, b"cutlass_paro_dequant", [
        f"-arch=sm_{major}{minor}", f"-DSCALE={_DTYPES.index(scale)}", f"-DOUT={_DTYPES.index(out)}",
        f"-DNEG_WEIGHT={int(neg_weight)}", f"-DNEG_SCALES={int(neg_scales)}", f"-DNEG_ZEROS={int(neg_zeros)}",
        f"-DALIGN={align}", f"-DROWS={rows}", "--ftz=false",
    ])


def _decode(weight, scales, zeros, result, group, start, tile):
    step = 2
    rows, width = weight.shape
    row_blocks = (rows + step * 4 - 1) // (step * 4)
    planes = (row_blocks + 65534) // 65535
    grid = ((tile + 31) // 32, (row_blocks + planes - 1) // planes, planes)
    align = 16 if scales.data_ptr() % 16 == 0 else scales.element_size()
    with torch.cuda.device(weight.device):
        _, kernel = _kernel(
            weight.device, scales.dtype, result.dtype, align, step, weight.is_neg(), scales.is_neg(), zeros.is_neg(),
        )
        stream = torch.cuda.current_stream(weight.device).cuda_stream
        args = (weight.data_ptr(), scales.data_ptr(), zeros.data_ptr(), result.data_ptr(), width, start, tile, rows, group)
        _check(driver.cuLaunchKernel(kernel, *grid, 128, 1, 1, 0, stream, (args, _TYPES), 0))
    return result


def paro_dequantize(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    qzeros: torch.Tensor,
    block_size_x: int = 32,
    block_size_y: int = 32,
    dtype: torch.dtype | None = None,
    col_start: int = 0,
    col_stop: int | None = None,
) -> torch.Tensor:
    """Reconstruct the dense AWQ weight, optionally in ``dtype`` and a column range.

    The kernel accumulates the affine decode in registers and casts once at
    the store.  When the caller needs a narrower activation dtype than the
    stored scales (for example FP32 scales with an FP16 activation), writing
    the narrower dtype directly avoids materializing a full-width weight copy
    before the cast.  ``col_start`` and ``col_stop`` select an output-column
    range (both multiples of eight) that is decoded directly from the full
    packed operands without first copying the selected packed columns.
    """

    K = qweight.shape[0]
    N = scales.shape[1]
    if qweight.device != scales.device or qweight.device != qzeros.device:
        raise ValueError("Paro dequantization inputs must share one device.")
    if not K or not qzeros.shape[0] or K % qzeros.shape[0]:
        raise ValueError("Paro dequantization requires complete groups.")
    group_size = K // qzeros.shape[0]
    if col_stop is None:
        col_stop = N

    if (not N or N % 8 or scales.shape != (K // group_size, N)
            or qweight.shape != (K, N // 8) or qzeros.shape != (K // group_size, N // 8)):
        raise ValueError("Paro requires eight packed columns per weight and zero-point word.")
    assert group_size in SUPPORTED_GROUP_SIZES or group_size == K
    assert 0 <= col_start <= col_stop <= N
    assert col_start % 8 == 0 and col_stop % 8 == 0

    # The dequant kernel uses dense offsets for all packed operands.
    qweight = qweight.contiguous()
    scales = scales.contiguous()
    qzeros = qzeros.contiguous()

    word_start = col_start // 8
    tile_words = (col_stop - col_start) // 8
    result = torch.empty(
        qweight.shape[0],
        tile_words * 8,
        device=qweight.device,
        dtype=scales.dtype if dtype is None else dtype,
    )

    if not tile_words:
        return result
    # Large 16-bit outputs are bandwidth bound. On GB10 Triton can still
    # win there, especially with FP32 scales. Keep standalone CUDA usable.
    prefer_triton = result.element_size() == 2 and result.numel() > 16_777_216
    if (driver is not None and torch.version.hip is None and qweight.is_cuda
            and not torch.compiler.is_compiling()
            and qweight.dtype == qzeros.dtype == torch.int32
            and scales.dtype in _DTYPES and result.dtype in _DTYPES
            and torch.cuda.get_device_capability(qweight.device)[0] >= 8
            and (not prefer_triton or importlib.util.find_spec("triton") is None)):
        return _decode(qweight, scales, qzeros, result, group_size, word_start, tile_words)

    from gptqmodel.quantization.awq.modules.triton.dequant import _dequantize_fallback

    # Triton broadcasts one metadata row per tile. Multi-group sizes are
    # powers of two, so limiting the tile height keeps every tile in one group.
    if qzeros.shape[0] > 1:
        block_size_y = min(block_size_y, group_size)
    return _dequantize_fallback(
        qweight, scales, qzeros, group_size, result, word_start, tile_words, block_size_x, block_size_y, paro=True,
    )
