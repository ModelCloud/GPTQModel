# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Decode packed AWQ GEMM weights on the current device stream.

An int32 word holds eight INT4 columns, even lanes followed by odd lanes.
CUDA threads write one aligned 16-byte output each, including on partial
tiles. Input scales may have an unaligned contiguous storage offset. FP64
output uses FP64 multiplication. Other outputs multiply in FP32 and round
once. The output is the only allocation and belongs to the current operation.

ROCm and installations without CUDA bindings retain the Triton decoder.
"""

import ctypes
import functools
from pathlib import Path

import torch

from .triton.scheduler import SUPPORTED_GROUP_SIZES


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_SOURCE = Path(__file__).resolve().parents[4] / "gptqmodel_ext/awq/nvrtc/dequant.cu"
_TYPES = (ctypes.c_void_p,) * 4 + (ctypes.c_longlong,) * 3
_DTYPES = (torch.float32, torch.float16, torch.bfloat16, torch.float64)


@functools.cache
def _kernel(device, scale, output):
    major, minor = torch.cuda.get_device_capability(device)
    return compile_cuda(_SOURCE, b"cutlass_awq_dequant", [
        f"-arch=sm_{major}{minor}", f"-DSCALE={_DTYPES.index(scale)}", f"-DOUTPUT={_DTYPES.index(output)}",
    ])


def native_available(device):
    return device.type == "cuda" and driver is not None and torch.version.hip is None


def awq_dequantize(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    block_size_x: int = 32,
    block_size_y: int = 32,
    *,
    output_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Decode GEMM-packed INT4 weights into one operation-local matrix.

    Preserve legacy tile validation for callers that also target ROCm.
    """
    if qweight.ndim != 2 or scales.ndim != 2 or zeros.ndim != 2:
        raise ValueError("AWQ tensors must be rank-2")
    K = qweight.shape[0]
    M = scales.shape[1]
    if K <= 0 or M <= 0 or scales.shape[0] <= 0 or K % scales.shape[0] != 0:
        raise ValueError("invalid AWQ dequantization shapes")
    group_size = K // scales.shape[0]
    if (
        qweight.shape[1] != M // 8
        or scales.shape != (K // group_size, M)
        or zeros.shape != (K // group_size, M // 8)
    ):
        raise ValueError("AWQ scale/zero shapes do not match packed weight")
    if M % 8:
        raise ValueError("AWQ packed output features must be a multiple of 8")
    if group_size not in SUPPORTED_GROUP_SIZES and group_size != K:
        raise ValueError(f"unsupported AWQ group_size={group_size}")
    if qweight.dtype != torch.int32 or zeros.dtype != torch.int32:
        raise ValueError("AWQ dequantization requires int32 weights and zeros")
    if scales.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("AWQ dequantization requires float16, bfloat16 or float32 scales")
    if output_dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        raise ValueError("AWQ dequantization supports float16, bfloat16, float32 and float64 output")
    if scales.dtype != torch.float16 and output_dtype not in (torch.float32, torch.float64):
        raise ValueError(
            "AWQ dequantization with non-float16 scales requires float32 or float64 output"
        )
    if qweight.device != scales.device or qweight.device != zeros.device:
        raise ValueError("AWQ dequantization tensors must be on the same device")
    if not all(t.is_contiguous() for t in (qweight, zeros, scales)):
        raise ValueError("AWQ dequantization tensors must be contiguous")
    # Both tile axes must be legal for the portable fallback.
    for name, size in (("block_size_x", block_size_x), ("block_size_y", block_size_y)):
        if not isinstance(size, int) or size <= 0 or size & (size - 1):
            raise ValueError(f"AWQ dequantization {name} ({size}) must be a positive power of two")

    # Each row tile broadcasts one group's zeros and scales. With one group
    # every tile starts in that group and the row mask covers any partial tail.
    if scales.shape[0] > 1 and group_size % block_size_y:
        raise ValueError(
            f"AWQ dequantization block_size_y ({block_size_y}) must divide "
            f"group_size ({group_size}) when there are multiple groups"
        )

    if not qweight.is_cuda:
        raise ValueError("AWQ dequantization requires CUDA or ROCm tensors")
    result = torch.empty(
        qweight.shape[0],
        qweight.shape[1] * 8,
        device=qweight.device,
        dtype=output_dtype,
    )

    if not native_available(qweight.device):
        from gptqmodel.quantization.awq.modules.triton.dequant import _dequantize_fallback

        return _dequantize_fallback(
            qweight, scales, zeros, group_size, result, 0, qweight.shape[1], block_size_x, block_size_y, paro=False,
        )

    cols = result.shape[1] * result.element_size() // 16
    count = result.shape[0] * cols
    with torch.cuda.device(qweight.device):
        _, kernel = _kernel(qweight.device, scales.dtype, result.dtype)
        stream = torch.cuda.current_stream(qweight.device).cuda_stream
        args = (qweight.data_ptr(), scales.data_ptr(), zeros.data_ptr(), result.data_ptr(), count, cols * group_size, cols)
        _check(driver.cuLaunchKernel(kernel, (count + 255) // 256, 1, 1, 256, 1, 1, 0, stream, (args, _TYPES), 0))
    return result
