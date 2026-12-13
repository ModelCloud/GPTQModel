# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Custom CUDA and HIP reductions for measured GPT-QModel norm shapes."""

from __future__ import annotations

import math

import torch

from ._gpu_bridge import KernelBuildError, load_kernel, supported_device


_LOW_PRECISION = (torch.float16, torch.bfloat16)
_FP32_ROWS = frozenset({(1024, 11008), (4096, 4096)})
_LOW_PRECISION_ROWS = frozenset({(2048, 8192), (4096, 8192)})
_HIP_SMALL_ROWS = frozenset({(32, 4096), (64, 4096), (128, 4096), (256, 4096)})
_HIP_WIDE_ROWS = frozenset({(128, 8192), (256, 8192)})
_HIP_GLOBAL_COUNTS = {
    torch.float32: (8 << 20, 16 << 20),
    torch.float16: (8 << 20, 16 << 20, 32 << 20),
    torch.bfloat16: (8 << 20,),
}


# The row sweeps measure both L2 and max-absolute reductions through dispatch.
# Low-precision entries cover both FP16 and BF16.
_ADA_FP32_WIDTHS = {
    6144: (32, 128, 170, 256, 341, 768, 1024, 1536),
    8192: (1536,),
    11008: (768, 1536),
    12288: (512, 768, 1024, 1536),
    14336: (512, 768, 1024),
}
_ADA_LOW_PRECISION_WIDTHS = {
    6144: (170, 341),
    8192: (1536,),
    11008: (1536, 2048),
    12288: (1536, 2048),
    14336: (1024, 1536),
}
_RDNA4_FP32_WIDTHS = {
    2048: (4096,),
    4096: (384, 768, 2048),
    5120: (32, 64, 128, 256, 384, 409),
    6144: (32, 64, 128, 170, 256, 341, 384, 768),
    8192: (384, 512, 768),
    11008: (128, 190, 256, 384, 768, 1536),
    12288: (128, 170, 256, 384, 768),
    14336: (128, 146, 256, 384, 768),
}
_RDNA4_LOW_PRECISION_WIDTHS = {
    2048: (4096,),
    3072: (4096,),
    4096: (4096,),
    5120: (204, 384, 409, 768),
    6144: (32, 64, 128, 170, 256, 341, 384, 768),
    8192: (384, 512, 768, 1024, 1536),
    11008: (128, 256, 384, 512, 768, 1024, 1536, 2048),
    12288: (128, 256, 384, 512, 768, 1536, 2048),
    14336: (128, 256, 384, 512, 768, 1536, 2048),
}


def vector_norm_supported(x: torch.Tensor, ord=2, dim=None, dtype=None, *, keepdim=False) -> bool:
    """Check the validated envelope without compilation or synchronization."""
    if (
        type(x) is not torch.Tensor
        or x.device.type != "cuda"
        or x.requires_grad
        or torch.autograd.forward_ad._current_level >= 0
        or x.is_neg()
        or x.dim() == 0
        or not x.is_contiguous()
        or x.storage_offset() % 4
        or type(ord) not in (int, float)
        or ord not in (2, math.inf)
        or type(keepdim) is not bool
    ):
        return False
    fp32 = x.dtype == torch.float32
    if fp32:
        if dtype not in (None, torch.float32):
            return False
    elif x.dtype not in _LOW_PRECISION or (
        dtype != torch.float32 and (ord != math.inf or dtype not in (None, x.dtype))
    ):
        return False

    if dim is None:
        if ord != 2:
            return False
        count = x.numel()
        if torch.version.hip:
            supported = count in _HIP_GLOBAL_COUNTS[x.dtype]
        else:
            supported = count == (16 << 20 if fp32 else 32 << 20)
    elif type(dim) is int and dim in (-1, x.dim() - 1) and x.shape[-1] > 0:
        width = x.shape[-1]
        shape = (x.numel() // width, width)
        supported = shape in (_FP32_ROWS if fp32 else _LOW_PRECISION_ROWS)
        if torch.version.hip:
            supported |= shape in _HIP_WIDE_ROWS or (
                shape in _HIP_SMALL_ROWS and (x.dtype != torch.float16 or ord == math.inf)
            )
        else:
            supported |= fp32 and shape == (1024, 8192)
        if not supported and (fp32 or ord == 2 or dtype != torch.float32):
            if torch.version.hip:
                row_counts = _RDNA4_FP32_WIDTHS if fp32 else _RDNA4_LOW_PRECISION_WIDTHS
            else:
                row_counts = _ADA_FP32_WIDTHS if fp32 else _ADA_LOW_PRECISION_WIDTHS
            supported = shape[0] in row_counts.get(width, ())
    else:
        return False
    return supported and supported_device(x)


def vector_norm(x: torch.Tensor, ord=2, dim=None, keepdim=False, dtype=None) -> torch.Tensor:
    """Compute a supported norm with forward-only native GPU kernels."""
    if torch._C._are_functorch_transforms_active() or not vector_norm_supported(
        x, ord=ord, dim=dim, dtype=dtype, keepdim=keepdim
    ):
        raise ValueError("vector_norm operands fall outside the validated CUDA/ROCm envelope")
    return _unchecked_vector_norm(x, ord=ord, dim=dim, keepdim=keepdim, dtype=dtype)


def _unchecked_vector_norm(x, ord=2, dim=None, keepdim=False, dtype=None):
    if dtype is None:
        dtype = x.dtype
        if dtype in _LOW_PRECISION and torch.is_autocast_enabled("cuda"):
            dtype = torch.float32
    return load_kernel("vector_norm").vector_norm(x, dim is None, ord == math.inf, keepdim, dtype)


def range_safe_vector_norm_rows(x: torch.Tensor) -> torch.Tensor:
    """Compute FP64 row norms, accumulating wide only on exceptional native rows."""
    if x.device.type == "cpu" and x.dtype in (torch.bfloat16, torch.float32):
        norms = torch.linalg.vector_norm(x, dim=1, dtype=torch.float32).double()
        exceptional = torch.where(norms.isinf() | (norms < 2.0**-63))[0]
        rows = x.index_select(0, exceptional)
        norms.index_copy_(0, exceptional, torch.linalg.vector_norm(rows, dim=1, dtype=torch.float64))
        return norms
    if (
        x.dtype in (torch.bfloat16, torch.float32)
        and x.dim() == 2
        and all(0 < size <= 2**31 - 1 for size in x.shape)
        and not x.is_neg()
        and not x.requires_grad
        and not torch.compiler.is_compiling()
        and torch.autograd.forward_ad._current_level < 0
        and not torch._C._are_functorch_transforms_active()
        and supported_device(x)
    ):
        try:
            kernel = load_kernel("vector_norm")
        except KernelBuildError:
            pass
        else:
            return kernel.range_safe_vector_norm_rows(x)
    return torch.linalg.vector_norm(x, dim=1, dtype=torch.float64)
