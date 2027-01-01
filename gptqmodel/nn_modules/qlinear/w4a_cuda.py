# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""W4AFP8 input quantization and native FP8 group products.

The E4M3 MMA path needs Ada Lovelace or newer (SM 8.9+). It is shared by the
FP8 lane of every W4A policy, including the GB10 mixed recipes.
"""

from __future__ import annotations

import ctypes
import functools
from pathlib import Path

import torch

from ...utils.rocm import IS_ROCM
from ._activation_layout import iter_row_blocks, vector_width


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_EXT = Path(__file__).resolve().parents[3] / "gptqmodel_ext"
_PACK_TYPES = (ctypes.c_void_p,) * 3 + (
    ctypes.c_int,
    ctypes.c_longlong,
    ctypes.c_longlong,
    ctypes.c_longlong,
)
_UNPACK_TYPES = (ctypes.c_void_p,) * 2 + (ctypes.c_longlong,) * 5
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@functools.cache
def _kernel(device, dtype=None, threads=None, items=None, vec=None):
    major, minor = torch.cuda.get_device_capability(device)
    flags = [f"-arch=sm_{major}{minor}"]
    if dtype is None:
        return compile_cuda(_EXT / "fp8/unpack.cu", b"cutlass_w4a_unpack", flags)
    flags.extend(
        [
            "-DW4AFP8",
            f"-DTYPE={_DTYPES.index(dtype)}",
            f"-DTHREADS={threads}",
            f"-DITEMS={items}",
            f"-DVEC={vec}",
            "--ftz=false",
        ]
    )
    return compile_cuda(_EXT / "qqq/activation.cu", b"cutlass_w4a_quantize", flags)


_GEMM = (ctypes.c_void_p,) * 6 + (ctypes.c_longlong,) * 3
_GEMM_STRIDED = (ctypes.c_void_p,) * 6 + (ctypes.c_longlong,) * 11


@functools.cache
def _gemm(device, packed, scale, bias, output, aligned, strided=False, qaligned=False, col_mask=15):
    major, minor = torch.cuda.get_device_capability(device)
    flags = [
        f"-arch=sm_{major}{minor}",
        f"-DPACKED={int(packed)}",
        f"-DALIGNED={int(aligned)}",
        f"-DSTRIDED={int(strided)}",
        f"-DQALIGNED={int(qaligned)}",
        f"-DCOL_MASK={int(col_mask)}",
        f"-DSCALE={_DTYPES.index(scale)}",
        f"-DBIAS={_DTYPES.index(bias)}",
        f"-DOUTPUT={_DTYPES.index(output)}",
    ]
    return compile_cuda(_EXT / "fp8/grouped.cu", b"cutlass_grouped_fp8_gemm", flags)


_ROCM_UNSUPPORTED = "W4A kernels are CUDA-only and require NVIDIA E4M3 tensor cores."


def native_fp8_gemm_error():
    if IS_ROCM:
        return RuntimeError(_ROCM_UNSUPPORTED)
    if driver is None:
        return RuntimeError("W4AFP8 GEMM requires CUDA Python bindings with NVRTC.")
    return None


def _validate_fp8_linear_input(x: torch.Tensor, weight_device: torch.device, k: int) -> None:
    if x.device.type != "cuda" or weight_device != x.device:
        raise ValueError("W4AFP8 needs activation and prepared weights on the same CUDA device.")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("W4AFP8 supports FP16 and BF16 inputs.")
    if x.shape[-1] != k or k % 128:
        raise ValueError("W4AFP8 requires K divisible by 128 and matching the weight cache.")


def fp8_linear(
    x: torch.Tensor, weight_e4m3: torch.Tensor, scales: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """Run per-token E4M3 quantization and group-aware native FP8 MMA."""
    weight_rows, n = weight_e4m3.shape
    k = weight_rows * 8 if weight_e4m3.dtype == torch.int32 else weight_rows
    _validate_fp8_linear_input(x, weight_e4m3.device, k)
    shape = x.shape[:-1] + (n,)
    rows = x.numel() // k
    if rows == 0:
        return torch.empty(shape, device=x.device, dtype=x.dtype)
    q, row_scale = _fp8_pack_rows(x, k)
    return fp8_linear_prepacked(q, row_scale, weight_e4m3, scales, bias, x.dtype).reshape(shape)


def unpack_int4_to_e4m3(packed: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Decode packed GPTQ INT4 words into a caller-owned E4M3 buffer.

    The buffer is supplied by the caller so that this stays a bounded staging
    step owned by one forward: the module never keeps the result.
    """
    if IS_ROCM:
        raise NotImplementedError(_ROCM_UNSUPPORTED)
    if packed.device.type != "cuda":
        raise ValueError("Fused INT4 unpacking requires a CUDA tensor.")
    if out.dtype != torch.float8_e4m3fn:
        raise ValueError("Fused INT4 unpacking writes E4M3 only.")
    words, n = packed.shape
    k = words * 8
    if out.shape != (k, n):
        raise ValueError(f"E4M3 operand must be ({k}, {n}), got {tuple(out.shape)}.")
    if not k or not n:
        return out
    if packed.dtype != torch.int32 or packed.device != out.device:
        raise ValueError("Expected packed INT32 and output on the same device.")
    if driver is None or torch.cuda.get_device_capability(packed.device) < (8, 9):
        # All centered nibbles are exactly representable in E4M3. Convert
        # directly in copy_ and reuse one INT32 plane across the eight lanes.
        lane = torch.empty_like(packed)
        for i in range(8):
            torch.bitwise_right_shift(packed, 4 * i, out=lane)
            out[i::8].copy_(lane.bitwise_and_(15).sub_(8))
        return out
    with torch.cuda.device(packed.device):
        _, kernel = _kernel(packed.device)
        args = (packed.data_ptr(), out.data_ptr(), n, *packed.stride(), *out.stride())
        stream = torch.cuda.current_stream(packed.device).cuda_stream
        _check(
            driver.cuLaunchKernel(kernel, words, (n + 255) // 256, 1, 256, 1, 1, 0, stream, (args, _UNPACK_TYPES), 0)
        )
    return out


def fp8_pack(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode CUDA [rows, K] with one E4M3 scale per row."""
    if IS_ROCM:
        raise NotImplementedError(_ROCM_UNSUPPORTED)
    if x.ndim != 2 or x.device.type != "cuda":
        raise ValueError("FP8 packing expects a CUDA [rows, K] tensor.")
    rows, k = x.shape
    if not rows or not k:
        q = torch.empty((rows, k), device=x.device, dtype=torch.float8_e4m3fn)
        row_scale = torch.empty((rows,), device=x.device, dtype=torch.float32)
        if rows:
            row_scale.fill_(1.0)
        return q, row_scale
    return _fp8_pack_rows(x, k)


def _fp8_pack_fallback(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # The infinity norm equals abs().amax() for finite, infinite and NaN
    # values without materializing a full absolute-value plane.  A private
    # FP32 copy owns the scale, clamp and cast in place.
    xf = x.float() if x.dtype != torch.float32 else x.clone()
    scale = torch.linalg.vector_norm(xf, ord=float("inf"), dim=-1) / 448.0
    scale = torch.where(scale == 0, 1.0, scale)
    xf.div_(scale[:, None]).clamp_(-448, 448)
    return xf.to(torch.float8_e4m3fn), scale


def _fp8_pack_rows(x: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize rows of ``width`` from any leading shape without copying."""
    rows = x.numel() // width
    if not rows:
        return (
            torch.empty((0, width), device=x.device, dtype=torch.float8_e4m3fn),
            torch.empty((0,), device=x.device, dtype=torch.float32),
        )
    if (
        driver is None
        or x.dtype not in _DTYPES
        or width > 32768
        or torch.cuda.get_device_capability(x.device) < (8, 9)
    ):
        flat = x if x.ndim == 2 else x.contiguous().reshape(rows, width)
        return _fp8_pack_fallback(flat)
    if (x.ndim >= 2 and x.stride(-1) != 1) or width % 4 or (x.data_ptr() % (4 * x.element_size())):
        vec = 1
    else:
        vec = vector_width(x, width)
    if vec != 4:
        # A column-strided or unaligned view cannot use the vectorized row
        # quantizer; keep the contiguous staging that path was tuned for.
        x = x.contiguous() if x.ndim == 2 else x.contiguous().reshape(rows, width)
        vec = 4 if width % 4 == 0 and x.data_ptr() % (4 * x.element_size()) == 0 else 1
    q = torch.empty((rows, width), device=x.device, dtype=torch.float8_e4m3fn)
    row_scale = torch.empty((rows,), device=x.device, dtype=torch.float32)
    threads = 128 if width <= 2048 else 256 if width <= 8192 else 512 if width <= 16384 else 1024
    items = ((width + threads * vec - 1) // (threads * vec)) * vec
    with torch.cuda.device(x.device):
        _, kernel = _kernel(x.device, x.dtype, threads, items, vec)
        stream = torch.cuda.current_stream(x.device).cuda_stream
        if x.is_contiguous():
            args = (x.data_ptr(), q.data_ptr(), row_scale.data_ptr(), width, width, 1, 0)
            _check(driver.cuLaunchKernel(kernel, rows, 1, 1, threads, 1, 1, 0, stream, (args, _PACK_TYPES), 0))
        else:
            for base_ptr, rows_block, row_stride, col_stride, outer_stride, outer_count, row_base in iter_row_blocks(
                x, width
            ):
                args = (
                    base_ptr,
                    q.data_ptr() + row_base * width,
                    row_scale.data_ptr() + row_base * 4,
                    width,
                    row_stride,
                    col_stride,
                    outer_stride,
                )
                _check(
                    driver.cuLaunchKernel(
                        kernel, rows_block, outer_count, 1, threads, 1, 1, 0, stream, (args, _PACK_TYPES), 0
                    )
                )
    return q, row_scale


def _validate_prepacked_fp8_input(
    q: torch.Tensor,
    row_scale: torch.Tensor,
    weight_device: torch.device,
    k: int,
    scales: torch.Tensor,
    bias: torch.Tensor | None,
) -> None:
    unsupported = native_fp8_gemm_error()
    if unsupported is not None:
        raise unsupported
    if q.dtype != torch.float8_e4m3fn or q.ndim != 2 or q.shape[1] != k:
        raise ValueError("FP8 operand has the wrong dtype or K dimension.")
    if (
        q.device.type != "cuda"
        or q.device != weight_device
        or q.device != row_scale.device
        or q.device != scales.device
        or (bias is not None and bias.device != q.device)
    ):
        raise ValueError("FP8 codes, scales, weights, and bias must share one CUDA device.")
    if row_scale.shape != (q.shape[0],) or row_scale.dtype != torch.float32 or k % 128:
        raise ValueError("FP8 operand requires one FP32 scale per row and K divisible by 128.")


def fp8_linear_prepacked(
    q: torch.Tensor,
    row_scale: torch.Tensor,
    weight_e4m3: torch.Tensor,
    scales: torch.Tensor,
    bias: torch.Tensor | None,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Consume encoded FP8 and E4M3 weights or centered GPTQ packed words."""
    weight_rows, n = weight_e4m3.shape
    packed_weight = weight_e4m3.dtype == torch.int32
    k = weight_rows * 8 if packed_weight else weight_rows
    _validate_prepacked_fp8_input(q, row_scale, weight_e4m3.device, k, scales, bias)
    rows = q.shape[0]
    output = torch.empty((rows, n), device=q.device, dtype=output_dtype)
    if not rows or not n:
        return output
    if not packed_weight and weight_e4m3.dtype != torch.float8_e4m3fn:
        raise ValueError("Expected E4M3 or packed INT32 weight.")
    if scales.numel() != k // 128 * n or (bias is not None and bias.numel() != n):
        raise ValueError("FP8 group scales and bias must match the weight dimensions.")

    def is_dense():
        return (
            q.is_contiguous()
            and q.data_ptr() % 4 == 0
            and row_scale.is_contiguous()
            and weight_e4m3.is_contiguous()
            and scales.is_contiguous()
            and (bias is None or bias.is_contiguous())
        )

    dense = is_dense()
    if not dense:
        q_rs, q_cs = q.stride()
        if q_cs != 1 or q_rs % 4 or q.data_ptr() % 4:
            q = q.contiguous()
            if q.data_ptr() % 4:
                q = q.clone()
        w_rs, w_cs = weight_e4m3.stride()
        if packed_weight:
            if w_cs != 1:
                weight_e4m3 = weight_e4m3.contiguous()
        elif w_cs != 1 or w_rs % 4 or weight_e4m3.data_ptr() % 4 or n % 4:
            weight_e4m3 = weight_e4m3.contiguous()
        dense = is_dense()
    if dense:
        aligned = n % 4 == 0 and weight_e4m3.data_ptr() % 4 == 0
        qaligned = True
        col_mask = 15
        args = (
            q.data_ptr(),
            weight_e4m3.data_ptr(),
            scales.data_ptr(),
            row_scale.data_ptr(),
            bias.data_ptr() if bias is not None else 0,
            output.data_ptr(),
            rows,
            n,
            k,
        )
        arg_types = _GEMM
    else:
        aligned = (
            not packed_weight
            and weight_e4m3.stride(1) == 1
            and weight_e4m3.stride(0) % 4 == 0
            and weight_e4m3.data_ptr() % 4 == 0
            and n % 4 == 0
        )
        q_rs, q_cs = q.stride()
        qaligned = True
        w_rs, w_cs = weight_e4m3.stride()
        if scales.is_contiguous():
            s_rs, s_cs = n, 1
        elif scales.ndim == 1:
            s_rs, s_cs = scales.stride(0) * n, scales.stride(0)
        elif scales.ndim == 2 and tuple(scales.shape) == (k // 128, n):
            s_rs, s_cs = scales.stride()
        else:
            scales = scales.contiguous()
            s_rs, s_cs = n, 1
        t_s = row_scale.stride(0)
        if bias is None:
            b_s = 0
        elif bias.is_contiguous():
            b_s = 1
        elif bias.ndim == 1:
            b_s = bias.stride(0)
        else:
            bias = bias.contiguous()
            b_s = 1
        col_mask = int(weight_e4m3.stride(1) == 1) | int(s_cs == 1) << 1 | int(t_s == 1) << 2 | int(b_s == 1) << 3
        args = (
            q.data_ptr(),
            weight_e4m3.data_ptr(),
            scales.data_ptr(),
            row_scale.data_ptr(),
            bias.data_ptr() if bias is not None else 0,
            output.data_ptr(),
            rows,
            n,
            k,
            q_rs,
            q_cs,
            w_rs,
            w_cs,
            s_rs,
            s_cs,
            t_s,
            b_s,
        )
        arg_types = _GEMM_STRIDED
    with torch.cuda.device(q.device):
        _, kernel = _gemm(
            q.device,
            packed_weight,
            scales.dtype,
            torch.float32 if bias is None else bias.dtype,
            output_dtype,
            aligned,
            not dense,
            qaligned,
            col_mask,
        )
        stream = torch.cuda.current_stream(q.device).cuda_stream
        threads = 32 if rows <= 16 else 128
        tiles = (rows + threads // 2 - 1) // (threads // 2)
        grid = ((n + 31) // 32, min(tiles, 65535), (tiles + 65534) // 65535)
        if not packed_weight and 4096 < n <= 65535 * 32 and rows > 16 and tiles <= 65535:
            grid = (tiles, grid[0], 1)
        _check(driver.cuLaunchKernel(kernel, *grid, threads, 1, 1, 0, stream, (args, arg_types), 0))
    return output
