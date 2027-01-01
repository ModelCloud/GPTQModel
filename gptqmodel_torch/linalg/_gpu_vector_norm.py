# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Custom CUDA and HIP reductions for measured GPT-QModel norm shapes."""

from __future__ import annotations

import math

import torch

from ._gpu_bridge import KernelBuildError, _device_target, load_kernel, supported_device


_LOW_PRECISION = (torch.float16, torch.bfloat16)
_FP32_ROWS = frozenset({(1024, 11008), (4096, 4096)})
_LOW_PRECISION_ROWS = frozenset({(2048, 8192), (4096, 8192)})
_HIP_SMALL_ROWS = frozenset({(32, 4096), (64, 4096), (128, 4096), (256, 4096)})
_HIP_WIDE_ROWS = frozenset({(128, 8192), (256, 8192)})
#: Measured element-count ranges for whole-tensor L2 norms. The RTX 4090 and
#: RTX 5090 keep winning while the tensor fits their L2 cache; the R9700 wins
#: further out but loses at a few intermediate sizes, so its low-precision
#: ranges leave those gaps on Torch.
_CUDA_GLOBAL_BANDS = {
    torch.float32: ((1 << 20, 16 << 20),),
    torch.float16: ((1 << 20, 64 << 20),),
    torch.bfloat16: ((1 << 20, 64 << 20),),
}
_HIP_GLOBAL_BANDS = {
    torch.float32: ((1 << 20, 128 << 20),),
    torch.float16: ((1 << 20, 2 << 20), (8 << 20, 12 << 20), (32 << 20, 128 << 20)),
    torch.bfloat16: ((1 << 20, 2 << 20), (8 << 20, 12 << 20), (32 << 20, 128 << 20)),
}

#: Torch's non-last-axis CUDA reduction widens the whole low-precision input
#: before reducing. Above this many FP32 bytes, prefer the measured native
#: feature-axis kernel even when its speed band does not include the shape.
_FEATURE_NORM_FALLBACK_BYTES = 8 << 20

#: Maximum elements in one Torch fallback tile for the base feature-axis FP64
#: path when the native feature kernel is unavailable.
_FEATURE_NORM_TILE_ELEMENTS = 1 << 20

#: Maximum elements in one Torch fallback tile for last-axis and global FP64
#: output.  A 4 Mi-element tile keeps launch overhead below Torch's full-plane
#: path for the orders routed through the tiled/chunked fallback.
_NORM_TILE_ELEMENTS = 4 << 20

#: Maximum rows copied for one CPU exceptional-norm recomputation.
_CPU_EXCEPTIONAL_ROW_ELEMENTS = 1 << 20


def _global_norm_supported(count: int, dtype: torch.dtype) -> bool:
    bands = _HIP_GLOBAL_BANDS if torch.version.hip else _CUDA_GLOBAL_BANDS
    return any(low <= count <= high for low, high in bands.get(dtype, ()))


# The row sweeps measure both L2 and max-absolute reductions through dispatch.
# Low-precision entries cover both FP16 and BF16.
_ADA_FP32_WIDTHS = {
    6144: (32, 128, 170, 256, 341, 768, 1024, 1536),
    8192: (1536,),
    11008: (768, 1536),
    12288: (512, 768, 1024, 1536),
    14336: (512, 768, 1024),
}
#: Row counts measured for the low-precision row-norm bands.
_MEASURED_ROWS = (16, 32, 64, 96, 128, 170, 192, 256, 341, 384, 512, 768, 1024, 1536, 2048, 3072)
_MEASURED_ROWS_TO_2048 = _MEASURED_ROWS[:-1]
_ADA_LOW_PRECISION_WIDTHS = {
    2048: _MEASURED_ROWS,
    2560: _MEASURED_ROWS,
    3072: _MEASURED_ROWS,
    3584: _MEASURED_ROWS,
    4096: _MEASURED_ROWS,
    5120: _MEASURED_ROWS,
    6144: _MEASURED_ROWS,
    8192: _MEASURED_ROWS,
    11008: _MEASURED_ROWS,
    12288: _MEASURED_ROWS,
    14336: _MEASURED_ROWS_TO_2048,
    16384: _MEASURED_ROWS_TO_2048,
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
    2048: (16, 32, 64, 96, 128, 170, 192, 256, 341, 384, 768, 3072, 4096),
    2560: (16, 32, 64, 96, 128, 170, 192, 256, 341, 384, 768, 3072, 4096),
    3072: (16, 32, 64, 96, 128, 170, 192, 256, 341, 384, 768, 4096),
    3584: (16, 32, 64, 96, 128, 170, 192, 256, 341, 384, 768, 4096),
    4096: (16, 32, 64, 96, 128, 170, 192, 256, 341, 384, 768, 3072, 4096),
    5120: (16, 32, 64, 96, 128, 170, 192, 256, 341, 384, 204, 409, 768),
    6144: (16, 32, 64, 96, 128, 170, 192, 256, 341, 384, 768),
    8192: (96, 128, 170, 192, 256, 341, 384, 512, 768, 1024, 1536),
    11008: (128, 170, 192, 256, 341, 384, 512, 768, 1024, 1536, 2048, 3072),
    12288: (128, 170, 192, 256, 341, 384, 512, 768, 1024, 1536, 2048),
    14336: (128, 170, 192, 256, 341, 384, 512, 768, 1024, 1536, 2048),
    16384: (128, 170, 192, 256, 341, 384, 512, 768, 1024, 1536, 2048),
}


#: Measured feature-axis FP16/BF16 L2 bands, as inclusive row-count intervals
#: per width. Each interval won on both dtypes when timed through the public
#: dispatcher against Torch on that target; rows outside the intervals keep
#: the Torch reduction. Wider matrices lose the native path quickly because
#: the reduction becomes memory bound.
_FEATURE_NORM_BANDS = {
    "sm_89": {
        256: ((8, 4096),),
        384: ((8, 4096),),
        512: ((8, 4096),),
        640: ((8, 4096),),
        768: ((8, 4096),),
        1024: ((8, 2048),),
        1536: ((8, 1536),),
        2048: ((8, 1024),),
        3072: ((8, 1024),),
        4096: ((8, 768),),
        5120: ((8, 16), (64, 768)),
        6144: ((8, 16), (128, 512)),
        8192: ((128, 512),),
        11008: ((8, 512),),
        12288: ((8, 512),),
        14336: ((8, 512),),
        16384: ((8, 512),),
    },
    "sm_120": {
        256: ((8, 4096),),
        384: ((8, 4096),),
        512: ((8, 4096),),
        640: ((8, 4096),),
        768: ((8, 4096),),
        1024: ((8, 4096),),
        1536: ((8, 3072),),
        2048: ((8, 2048),),
        3072: ((16, 2048),),
        4096: ((16, 1536),),
        5120: ((128, 1024),),
        6144: ((128, 1024),),
        8192: ((128, 1024),),
        11008: ((8, 768),),
        12288: ((8, 768),),
        14336: ((8, 768),),
        16384: ((8, 768),),
    },
    "gfx1201": {
        256: ((8, 1536),),
        384: ((8, 1536),),
        512: ((8, 1536),),
        640: ((8, 1536),),
        768: ((16, 1536),),
        1024: ((16, 4096),),
        1536: ((32, 4096),),
        2048: ((32, 4096),),
        3072: ((512, 1536), (3072, 4096)),
        4096: ((768, 1536),),
        5120: ((1024, 2048),),
        11008: ((8, 128),),
        12288: ((8, 128),),
        14336: ((8, 128),),
        16384: ((8, 32),),
    },
}


def _feature_norm_rows_supported(rows: int, width: int, target: str) -> bool:
    """Return the measured feature-axis FP16/BF16 L2 envelope."""
    return any(low <= rows <= high for low, high in _FEATURE_NORM_BANDS.get(target, {}).get(width, ()))


def _blackwell_rows_supported(rows: int, width: int, fp32: bool) -> bool:
    if fp32:
        bands = {
            5120: (16, 2048),
            6144: (32, 1536),
            8192: (1024, 1536),
            11008: (768, 1536),
            12288: (768, 1536),
            14336: (768, 1536),
            16384: (512, 1536),
        }
    else:
        # FP16 and BF16 row reductions won for both dtypes throughout these
        # row ranges in the Blackwell sweep.
        bands = {
            2048: (16, 3072),
            2560: (16, 3072),
            3072: (16, 3072),
            3584: (16, 3072),
            4096: (16, 3072),
            5120: (16, 3072),
            6144: (16, 4096),
            8192: (16, 4096),
            11008: (64, 4096),
            12288: (64, 4096),
            14336: (64, 2048),
            16384: (64, 3072),
        }
    band = bands.get(width)
    return band is not None and band[0] <= rows <= band[1]


def vector_norm_supported(x: torch.Tensor, ord=2, dim=None, keepdim=False, *, dtype=None, out=None) -> bool:
    """Check the validated envelope without compilation or synchronization."""
    feature_axis = (
        type(x) is torch.Tensor
        and type(dim) is int
        and x.dim() == 2
        and dim in (0, -2)
        and x.dtype in _LOW_PRECISION
        and ord == 2
        and dtype == torch.float32
    )
    if (
        out is not None
        or type(x) is not torch.Tensor
        or x.device.type != "cuda"
        or x.requires_grad
        or torch.autograd.forward_ad._current_level >= 0
        or x.is_neg()
        or x.dim() == 0
        or type(ord) not in (int, float)
        or ord not in (2, math.inf)
        or type(keepdim) is not bool
    ):
        return False
    if feature_axis:
        if x.shape[0] <= 0 or x.shape[1] <= 0 or x.stride(1) != 1 or x.stride(0) < x.shape[1]:
            return False
        target = _device_target(x.device)
        return target is not None and _feature_norm_rows_supported(x.shape[1], x.shape[0], target)
    if not x.is_contiguous() or x.storage_offset() % 4:
        return False
    fp32 = x.dtype == torch.float32
    if fp32:
        if dtype not in (None, torch.float32):
            return False
    elif x.dtype not in _LOW_PRECISION or (
        dtype != torch.float32 and (ord != math.inf or dtype not in (None, x.dtype))
    ):
        return False
    target = _device_target(x.device)
    if target is None:
        return False

    if dim is None:
        if ord != 2:
            return False
        supported = _global_norm_supported(x.numel(), x.dtype)
    elif type(dim) is int and dim in (-1, x.dim() - 1) and x.shape[-1] > 0:
        width = x.shape[-1]
        shape = (x.numel() // width, width)
        if target == "sm_120":
            return _blackwell_rows_supported(shape[0], width, fp32)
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
                if width == 5120 and not fp32:
                    supported = 16 <= shape[0] <= 256
                elif width == 6144:
                    supported = 16 <= shape[0] <= 64
                elif width == 16384:
                    supported = 128 <= shape[0] <= 384 if fp32 else 223 <= shape[0] <= 384
            else:
                row_counts = _ADA_FP32_WIDTHS if fp32 else _ADA_LOW_PRECISION_WIDTHS
            supported = supported or shape[0] in row_counts.get(width, ())
    else:
        return False
    return supported


def vector_norm(x: torch.Tensor, ord=2, dim=None, keepdim=False, dtype=None) -> torch.Tensor:
    """Compute a supported norm with forward-only native GPU kernels."""
    if torch._C._are_functorch_transforms_active() or not vector_norm_supported(
        x, ord=ord, dim=dim, dtype=dtype, keepdim=keepdim
    ):
        raise ValueError("vector_norm operands fall outside the validated CUDA/ROCm envelope")
    return _unchecked_vector_norm(x, ord=ord, dim=dim, keepdim=keepdim, dtype=dtype)


def _unchecked_vector_norm(x, ord=2, dim=None, keepdim=False, *, dtype=None, out=None):
    if dtype is None:
        dtype = x.dtype
        if dtype in _LOW_PRECISION and torch.is_autocast_enabled("cuda"):
            dtype = torch.float32
    kernel = load_kernel("vector_norm", x.device)
    if x.dim() == 2 and dim in (0, -2):
        compute_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        result = kernel.feature_norm(x, keepdim, float(ord), compute_dtype)
        if result.dtype != dtype:
            result = result.to(dtype)
        return result
    return kernel.vector_norm(x, dim is None, ord == math.inf, keepdim, dtype)


_NORM_INPUT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_INT32_MAX = (1 << 31) - 1


def _requested_dtype(x_dtype: torch.dtype, dtype):
    """Return the torch output dtype, or None when the request is invalid."""

    if dtype is None:
        return x_dtype
    if not isinstance(dtype, torch.dtype):
        return None
    if torch.promote_types(x_dtype, dtype) != dtype:
        return None
    return dtype


def _transpose_parent(x: torch.Tensor):
    """Return the contiguous parent of a transposed 2-D view, if one exists."""

    if x.dim() != 2 or x.is_contiguous():
        return None
    parent = x.transpose(0, 1)
    return parent if parent.is_contiguous() else None


def _feature_norm_native(x: torch.Tensor, ord, keepdim: bool, compute_dtype: torch.dtype):
    if x.dim() != 2 or x.shape[0] <= 0 or x.shape[1] <= 0:
        return None
    if x.dtype not in _NORM_INPUT_DTYPES:
        return None
    if x.stride(1) != 1 or x.stride(0) < x.shape[1]:
        return None
    if x.shape[0] > _INT32_MAX or x.shape[1] > _INT32_MAX:
        return None
    if not supported_device(x, kernel="vector_norm"):
        return None
    try:
        kernel = load_kernel("vector_norm", x.device)
    except KernelBuildError:
        return None
    return kernel.feature_norm(x, keepdim, float(ord), compute_dtype)


def _native_feature_norm(x: torch.Tensor, ord):
    return _feature_norm_native(x, ord, False, torch.float64)


def _row_norm_native(x: torch.Tensor, ord, out_dtype: torch.dtype):
    """Native row-wise L2 or +inf norm over the last axis of a 2-D tensor."""

    if x.dim() != 2 or not x.is_contiguous():
        return None
    if x.dtype not in _NORM_INPUT_DTYPES:
        return None
    if out_dtype not in (x.dtype, torch.float32, torch.float64):
        return None
    value = float(ord)
    if value != 2.0 and ord != math.inf:
        return None
    width = x.shape[-1]
    if width <= 0 or width % 4 or x.storage_offset() % 4:
        return None
    if x.data_ptr() % (x.element_size() * 4) or x.numel() > _INT32_MAX:
        return None
    if not supported_device(x, kernel="vector_norm"):
        return None
    try:
        kernel = load_kernel("vector_norm", x.device)
    except KernelBuildError:
        return None
    return kernel.vector_norm(x, False, ord == math.inf, False, out_dtype)


def _native_fp64_norm(x: torch.Tensor, ord, dim: int | None, keepdim: bool):
    if float(ord) == 2.0:
        maximum = False
    elif ord == math.inf:
        maximum = True
    else:
        return None
    if not x.is_contiguous() or x.numel() > _INT32_MAX:
        return None
    width = x.numel() if dim is None else x.shape[-1]
    if width % 4 or x.storage_offset() % 4:
        return None
    if x.data_ptr() % (x.element_size() * 4):
        return None
    try:
        kernel = load_kernel("vector_norm", x.device)
    except KernelBuildError:
        return None
    return kernel.vector_norm(x, dim is None, maximum, keepdim, torch.float64)


def _tiled_feature_norm(x: torch.Tensor, ord, dtype: torch.dtype):
    rows, width = x.shape
    columns = max(1, _FEATURE_NORM_TILE_ELEMENTS // max(1, rows))
    if columns >= width:
        return None
    tiles = [
        torch.linalg.vector_norm(
            x[:, start : start + columns],
            ord=ord,
            dim=0,
            keepdim=False,
            dtype=dtype,
        )
        for start in range(0, width, columns)
    ]
    return torch.cat(tiles, dim=0)


def _row_chunked_feature_norm(parent: torch.Tensor, ord):
    """Row-wise FP64 norm of a contiguous 2-D parent in bounded row chunks."""

    rows, width = parent.shape
    per_tile = max(1, _NORM_TILE_ELEMENTS // max(1, width))
    if per_tile >= rows:
        return None
    ord_value = float(ord)
    tiles = []
    for start in range(0, rows, per_tile):
        chunk = parent[start : start + per_tile]
        if not chunk.is_contiguous():
            chunk = chunk.contiguous()
        if ord_value == 0.0:
            out = (chunk != 0).sum(dim=1, dtype=torch.int32).to(torch.float64)
        else:
            wide = chunk.to(torch.float64)
            if ord_value == 1.0:
                wide.abs_()
                out = wide.sum(dim=1)
            elif ord_value == 2.0:
                wide.square_()
                out = wide.sum(dim=1).sqrt()
            elif ord_value == 3.0:
                wide.abs_().pow_(3.0)
                out = wide.sum(dim=1).pow(1.0 / 3.0)
            elif ord_value == math.inf:
                wide.abs_()
                out = wide.amax(dim=1)
            elif ord_value == -math.inf:
                wide.abs_()
                out = wide.amin(dim=1)
            else:
                wide.abs_().pow_(ord_value)
                out = wide.sum(dim=1).pow(1.0 / ord_value)
            del wide
        tiles.append(out)
    return torch.cat(tiles, dim=0)


def _tiled_last_axis_norm(x: torch.Tensor, ord, dtype, keepdim: bool):
    width = x.shape[-1]
    if width <= 0:
        return None
    if x.dim() == 2:
        rows = x.shape[0]
        values = x
        leading = (rows,)
    else:
        if not x.is_contiguous():
            return None
        values = x.reshape(-1, width)
        rows = values.shape[0]
        leading = x.shape[:-1]
    per_tile = max(1, _NORM_TILE_ELEMENTS // max(1, width))
    if per_tile >= rows:
        return None
    tiles = []
    for start in range(0, rows, per_tile):
        chunk = values[start : start + per_tile]
        if not chunk.is_contiguous():
            chunk = chunk.contiguous()
        tiles.append(
            torch.linalg.vector_norm(
                chunk,
                ord=ord,
                dim=-1,
                keepdim=False,
                dtype=dtype,
            )
        )
    result = torch.cat(tiles, dim=0)
    return result.reshape(leading + (1,) if keepdim else leading)


def _chunked_global_norm(x: torch.Tensor, ord, keepdim: bool):
    if not x.is_contiguous():
        return None
    flat = x.reshape(-1)
    total = flat.numel()
    if total <= _NORM_TILE_ELEMENTS:
        return None
    ord_value = float(ord)
    tile = _NORM_TILE_ELEMENTS
    if ord_value == 0.0:
        # Count with an INT32 reduction.  The integer count is exact and
        # order-independent, so the FP64 result is bitwise identical to
        # summing the whole chunk, without widening each chunk to INT64.
        accumulator = torch.zeros((), dtype=torch.float64, device=x.device)
        for start in range(0, total, tile):
            chunk = flat[start : start + tile]
            accumulator = accumulator + (chunk != 0).sum(dtype=torch.int32).to(torch.float64)
        result = accumulator
    elif ord_value == 1.0:
        accumulator = torch.zeros((), dtype=torch.float64, device=x.device)
        for start in range(0, total, tile):
            wide = flat[start : start + tile].to(torch.float64)
            wide.abs_()
            accumulator = accumulator + wide.sum()
            del wide
        result = accumulator
    elif ord_value == 3.0:
        accumulator = torch.zeros((), dtype=torch.float64, device=x.device)
        for start in range(0, total, tile):
            wide = flat[start : start + tile].to(torch.float64)
            wide.abs_().pow_(ord_value)
            accumulator = accumulator + wide.sum()
            del wide
        result = accumulator.pow(1.0 / ord_value)
    else:
        return None
    return result.reshape((1,) * x.dim()) if keepdim else result.reshape(())


def _chunked_global_norm_noncontiguous(x: torch.Tensor, ord, keepdim: bool):
    """Row-chunked global norm for a non-contiguous 2-D tensor."""

    if x.dim() != 2:
        return None
    rows, width = x.shape
    per_tile = max(1, _NORM_TILE_ELEMENTS // max(1, width))
    if per_tile >= rows:
        return None
    ord_value = float(ord)
    if ord_value not in (0.0, 1.0, 2.0, 3.0) and ord_value != math.inf:
        return None
    accumulator = torch.zeros((), dtype=torch.float64, device=x.device)
    if ord_value == 0.0:
        for start in range(0, rows, per_tile):
            chunk = x[start : start + per_tile]
            accumulator = accumulator + (chunk != 0).sum(dtype=torch.int32).to(torch.float64)
        result = accumulator
    elif ord_value in (1.0, 2.0, 3.0):
        for start in range(0, rows, per_tile):
            chunk = x[start : start + per_tile]
            if not chunk.is_contiguous():
                chunk = chunk.contiguous()
            wide = chunk.to(torch.float64)
            if ord_value == 1.0:
                wide.abs_()
            elif ord_value == 2.0:
                wide.square_()
            else:
                wide.abs_().pow_(ord_value)
            accumulator = accumulator + wide.sum()
            del wide
        if ord_value == 2.0:
            result = accumulator.sqrt()
        elif ord_value == 3.0:
            result = accumulator.pow(1.0 / 3.0)
        else:
            result = accumulator
    else:
        result = None
        for start in range(0, rows, per_tile):
            chunk = x[start : start + per_tile]
            if not chunk.is_contiguous():
                chunk = chunk.contiguous()
            wide = chunk.to(torch.float64)
            wide.abs_()
            value = wide.amax()
            del wide
            result = value if result is None else torch.maximum(result, value)
    return result.reshape((1,) * x.dim()) if keepdim else result.reshape(())


def _noncontiguous_2d_fp64_norm(x: torch.Tensor, ord, axis, keepdim: bool):
    """FP64-output norm for a non-contiguous 2-D tensor."""

    if x.dim() != 2 or x.is_contiguous():
        return None
    ord_value = float(ord)
    parent = _transpose_parent(x)
    if axis is None:
        if x.dtype not in _LOW_PRECISION:
            return None
        if parent is not None:
            if ord_value == 2.0 or ord_value == math.inf:
                result = _native_fp64_norm(parent, ord, None, keepdim)
            elif ord_value in (0.0, 1.0, 3.0):
                result = _chunked_global_norm(parent, ord, keepdim)
            else:
                result = None
            if result is not None:
                return result
        return _chunked_global_norm_noncontiguous(x, ord, keepdim)
    if axis == 1:
        if x.dtype in _NORM_INPUT_DTYPES and parent is not None:
            result = _feature_norm_native(parent, ord, False, torch.float64)
            if result is not None:
                return result.reshape(x.shape[0], 1) if keepdim else result
        return _tiled_last_axis_norm(x, ord, torch.float64, keepdim)
    if axis == 0:
        if x.dtype not in _NORM_INPUT_DTYPES:
            return None
        if (ord_value == 2.0 or ord_value == math.inf) and parent is not None:
            result = _row_norm_native(parent, ord, torch.float64)
            if result is not None:
                return result.reshape(1, x.shape[1]) if keepdim else result
        if parent is not None:
            result = _row_chunked_feature_norm(parent, ord)
            if result is not None:
                return result.reshape(1, x.shape[1]) if keepdim else result
        result = _tiled_feature_norm(x, ord, torch.float64)
        if result is not None:
            return result.reshape(1, x.shape[1]) if keepdim else result
        return None
    return None


def _noncontiguous_2d_last_norm(x: torch.Tensor, ord, requested: torch.dtype, keepdim: bool):
    """Last-axis norm for a non-contiguous 2-D tensor with non-FP64 output."""

    if x.dtype in _NORM_INPUT_DTYPES:
        parent = _transpose_parent(x)
        if parent is not None:
            result = _feature_norm_native(parent, ord, False, torch.float32)
            if result is not None:
                if result.dtype != requested:
                    result = result.to(requested)
                return result.reshape(x.shape[0], 1) if keepdim else result
    return _tiled_last_axis_norm(x, ord, requested, keepdim)


def vector_norm_fallback(x: torch.Tensor, ord=2, dim=None, keepdim=False, *, dtype=None, out=None, **kwargs):
    """Bounded-memory fallback for large CUDA vector norms.

    Torch's CUDA ``vector_norm`` materializes a full-plane temporary for a
    non-last-axis reduction, a non-contiguous layout or a float64 result.  The
    native feature kernel reads low-precision inputs directly and writes one
    scalar per column for every valid order on large 2-D feature-axis inputs;
    explicit low-precision output dtypes use the same native path.  Non-
    contiguous 2-D inputs use the contiguous parent layout when one exists and
    bounded row/column tiles otherwise.  Every other call keeps Torch's exact
    semantics.
    """

    # Cheap rejection for FP64-output shapes that stay on Torch, so those
    # calls do not pay for the full contract checks.
    if dtype == torch.float64 and type(x) is torch.Tensor and x.dim() >= 1:
        if dim is None:
            if x.numel() < 3 * _NORM_TILE_ELEMENTS:
                return None
        elif type(dim) is int:
            axis = dim if dim >= 0 else dim + x.dim()
            if axis < 0 or axis >= x.dim():
                return None
            if axis == x.dim() - 1:
                if x.numel() < 3 * _NORM_TILE_ELEMENTS:
                    return None
            elif axis == 0 and x.dim() == 2:
                if x.numel() * torch.float32.itemsize < _FEATURE_NORM_FALLBACK_BYTES:
                    return None
            else:
                return None

    if (
        kwargs
        or out is not None
        or type(x) is not torch.Tensor
        or x.device.type != "cuda"
        or x.dim() < 1
        or x.numel() == 0
        or type(dim) not in (int, type(None))
        or type(ord) not in (int, float)
        or (type(ord) is float and math.isnan(ord))
        or type(keepdim) is not bool
        or x.requires_grad
        or x.is_neg()
        or torch.compiler.is_compiling()
        or torch.autograd.forward_ad._current_level >= 0
        or torch._C._are_functorch_transforms_active()
        or torch.is_autocast_enabled("cuda")
    ):
        return None

    requested = _requested_dtype(x.dtype, dtype)
    if requested is None:
        return None
    elements = x.numel()
    if elements * torch.float32.itemsize < _FEATURE_NORM_FALLBACK_BYTES:
        return None
    axis = None
    if dim is not None and x.dim() > 1:
        axis = dim if dim >= 0 else dim + x.dim()
        if axis < 0 or axis >= x.dim():
            return None

    feature_layout = (
        x.dim() == 2
        and axis == 0
        and x.stride(1) == 1
        and x.stride(0) >= x.shape[1]
    )
    if feature_layout and x.dtype in _NORM_INPUT_DTYPES:
        if dtype == torch.float64:
            result = _feature_norm_native(x, ord, keepdim, torch.float64)
            if result is not None:
                return result
            if x.dtype in _LOW_PRECISION and elements >= 3 * _FEATURE_NORM_TILE_ELEMENTS:
                result = _tiled_feature_norm(x, ord, torch.float64)
                if result is not None:
                    return result.reshape(1, x.shape[1]) if keepdim else result
            return None
        if x.dtype in _LOW_PRECISION and requested in (torch.float32, x.dtype):
            result = _feature_norm_native(x, ord, keepdim, torch.float32)
            if result is not None:
                return result if result.dtype == requested else result.to(requested)
        return None

    if x.dim() == 2 and not x.is_contiguous():
        if dtype == torch.float64:
            return _noncontiguous_2d_fp64_norm(x, ord, axis, keepdim)
        if axis == 1 and x.stride(0) == 1:
            return _noncontiguous_2d_last_norm(x, ord, requested, keepdim)
        return None

    if dtype != torch.float64:
        return None

    if x.dtype not in _NORM_INPUT_DTYPES:
        return None
    ord_value = float(ord)

    if axis is None:
        if ord_value == 2.0 or ord_value == math.inf:
            return _native_fp64_norm(x, ord, None, keepdim)
        if ord_value in (0.0, 1.0, 3.0):
            return _chunked_global_norm(x, ord, keepdim)
        return None

    if axis == x.dim() - 1:
        if ord_value == 2.0 or ord_value == math.inf:
            result = _native_fp64_norm(x, ord, axis, keepdim)
            if result is not None:
                return result
            return _tiled_last_axis_norm(x, ord, torch.float64, keepdim)
        if ord_value in (0.0, 1.0, -math.inf):
            return _tiled_last_axis_norm(x, ord, torch.float64, keepdim)
        return None

    if x.stride(1) != 1 or x.stride(0) < x.shape[1]:
        return None

    if supported_device(x, kernel="vector_norm"):
        result = _native_feature_norm(x, ord)
        if result is not None:
            return result.reshape(1, x.shape[1]) if keepdim else result

    # Keep the base column-tile fallback when the native feature kernel is not
    # available on a low-precision input.
    if x.dtype in _LOW_PRECISION and elements >= 3 * _FEATURE_NORM_TILE_ELEMENTS:
        result = _tiled_feature_norm(x, ord, torch.float64)
        if result is not None:
            return result.reshape(1, x.shape[1]) if keepdim else result
    return None


def range_safe_vector_norm_rows(x: torch.Tensor) -> torch.Tensor:
    """Compute FP64 row norms, accumulating wide only on exceptional native rows."""
    if x.device.type == "cpu" and x.dtype in (torch.bfloat16, torch.float32):
        norms = torch.linalg.vector_norm(x, dim=1, dtype=torch.float32).double()
        width = x.shape[1]
        # Match CUDA needs_wide_sum. The loss from subnormal squares grows with row width.
        threshold = math.sqrt(width * torch.finfo(torch.float32).tiny)
        exceptional = torch.where(norms.isinf() | (norms < threshold))[0]
        step = max(1, _CPU_EXCEPTIONAL_ROW_ELEMENTS // max(1, width))
        for start in range(0, exceptional.numel(), step):
            indices = exceptional[start : start + step]
            rows = x.index_select(0, indices)
            norms.index_copy_(0, indices, torch.linalg.vector_norm(rows, dim=1, dtype=torch.float64))
        return norms
    if (
        x.dtype in (torch.bfloat16, torch.float32)
        and x.dim() == 2
        and x.layout == torch.strided
        and all(0 < size <= 2**31 - 1 for size in x.shape)
        and not x.is_neg()
        and not x.requires_grad
        and not torch.compiler.is_compiling()
        and torch.autograd.forward_ad._current_level < 0
        and not torch._C._are_functorch_transforms_active()
        and supported_device(x, kernel="vector_norm")
    ):
        try:
            kernel = load_kernel("vector_norm", x.device)
        except KernelBuildError:
            pass
        else:
            return kernel.range_safe_vector_norm_rows(x)
    return torch.linalg.vector_norm(x, dim=1, dtype=torch.float64)
