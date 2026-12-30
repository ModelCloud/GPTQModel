# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""W4AFP8 input quantization and native FP8 group products.

The E4M3 MMA path needs Ada Lovelace or newer (SM 8.9+). It is shared by the
FP8 lane of every W4A policy, including the GB10 mixed recipes.
"""

from __future__ import annotations

import ctypes
import functools
from contextlib import nullcontext
from pathlib import Path

import torch

from ...utils.rocm import IS_ROCM


try:
    from gptqmodel_torch._nvrtc import _check, compile_cuda, driver
except ImportError:
    driver = None


_EXT = Path(__file__).resolve().parents[3] / "gptqmodel_ext"
_PACK_TYPES = (ctypes.c_void_p,) * 3 + (ctypes.c_int,)
_UNPACK_TYPES = (ctypes.c_void_p,) * 2 + (ctypes.c_longlong,) * 5
_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


@functools.cache
def _kernel(device, dtype=None, threads=None, items=None, vec=None):
    major, minor = torch.cuda.get_device_capability(device)
    flags = [f"-arch=sm_{major}{minor}"]
    if dtype is None:
        return compile_cuda(_EXT / "fp8/unpack.cu", b"cutlass_w4a_unpack", flags)
    flags.extend(["-DW4AFP8", f"-DTYPE={_DTYPES.index(dtype)}", f"-DTHREADS={threads}",
                  f"-DITEMS={items}", f"-DVEC={vec}", "--ftz=false"])
    return compile_cuda(_EXT / "qqq/activation.cu", b"cutlass_w4a_quantize", flags)


# Only grouped GEMM needs Gluon.
try:
    import triton
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.nvidia.ampere import mma_v2
except ImportError:  # pragma: no cover - exercised on a build without mma_v2
    gluon = None
    gl = None
    mma_v2 = None


def _gluon_jit(fn=None, *, do_not_specialize=None):
    """Decorate ``fn`` with ``gluon.jit`` when Gluon is importable.

    Without a usable Gluon Ampere MMA the kernel cannot be lowered. Keep the
    definition so the module surface is stable, but leave it undecorated: the
    callers check :func:`native_fp8_gemm_error` first and report that error.
    """
    if fn is None:
        return lambda inner: _gluon_jit(inner, do_not_specialize=do_not_specialize)
    if gluon is None:
        return fn
    return gluon.jit(fn, do_not_specialize=do_not_specialize)


NATIVE_FP8_GEMM_MIN_TRITON = "3.6.0"

# HIP builds cannot lower any kernel in this module: the GEMM operands carry an
# ``NVMMADistributedLayout`` (``ttg.nvidia_mma``) and every E4M3 rounding step is
# a PTX instruction. Both are rejected by the AMD backend at compile time, so
# report the platform up front instead of surfacing a raw PassManager failure.
_ROCM_UNSUPPORTED = (
    "W4A kernels are CUDA-only: the FP8 GEMM is a Gluon `mma_v2` kernel "
    "that lowers to `ttg.nvidia_mma`, and the E4M3 rounding uses PTX "
    "(`cvt.rn.satfinite.e4m3x2.f32`). HIP supports neither (`Unsupported DotOp` "
    "on gfx1201). Use the portable Torch GPTQ kernel on ROCm."
)


def native_fp8_gemm_error() -> RuntimeError | None:
    """Return why the Gluon FP8 GEMM cannot run here, or ``None`` when it can."""
    if IS_ROCM:
        return RuntimeError(_ROCM_UNSUPPORTED)
    if mma_v2 is not None:
        return None
    return RuntimeError(
        "W4AFP8 native FP8 GEMM needs Triton >= "
        f"{NATIVE_FP8_GEMM_MIN_TRITON} (Gluon `mma_v2`); installed Triton is "
        f"{getattr(globals().get('triton'), '__version__', 'unknown')}."
    )


def _launch_device(device: torch.device):
    """Bind a Triton launch to the device that owns the operands.

    Triton launches into the *current* CUDA context, but a checkpoint sharded
    over several devices hands each layer operands on that layer's device.
    Without this guard a layer on cuda:1 fails with "Pointer argument cannot
    be accessed from Triton (cpu tensor?)" while cuda:0 is the current device.
    """
    if device.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.device(device)
    return nullcontext()


@_gluon_jit(do_not_specialize=["M"])
def cutlass_grouped_fp8_gemm(
    A, W, Scales, RowScale, Bias, Out,
    M, N: gl.constexpr, K: gl.constexpr,
    HAS_BIAS: gl.constexpr, PACKED_WEIGHT: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    mma_layout: gl.constexpr = gl.NVMMADistributedLayout(
        version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8]
    )
    # `M` is a runtime int (the token count) so a new batch size does not
    # recompile the kernel. Rows are 64-bit for the same reason as the
    # overflow fix: rows * N can exceed 2^31.
    rows = gl.program_id(0).to(gl.int64) * BM + gl.arange(0, BM, layout=gl.SliceLayout(1, layout))
    cols = gl.program_id(1) * BN + gl.arange(0, BN, layout=gl.SliceLayout(0, layout))
    ka = gl.arange(0, 128, layout=gl.SliceLayout(0, layout))
    kb = gl.arange(0, 128, layout=gl.SliceLayout(1, layout))
    total = gl.full((BM, BN), 0.0, gl.float32, layout=layout)
    for group in range(K // 128):
        kk_a = group * 128 + ka
        kk_b = group * 128 + kb
        a = gl.load(A + rows[:, None] * K + kk_a[None, :], rows[:, None] < M)
        if PACKED_WEIGHT:
            word = gl.load(
                W + (kk_b[:, None] // 8) * N + cols[None, :], cols[None, :] < N, other=0,
            )
            nibble = (word >> ((kk_b[:, None] % 8) * 4)) & 15
            b = (nibble.to(gl.float32) - 8.0).to(gl.float8e4nv)
        else:
            b = gl.load(W + kk_b[:, None] * N + cols[None, :], cols[None, :] < N)
        a_mma = gl.convert_layout(a, gl.DotOperandLayout(parent=mma_layout, operand_index=0, k_width=4))
        b_mma = gl.convert_layout(b, gl.DotOperandLayout(parent=mma_layout, operand_index=1, k_width=4))
        partial = gl.full((BM, BN), 0.0, gl.float32, layout=mma_layout)
        partial = mma_v2(a_mma, b_mma, partial)
        partial = gl.convert_layout(partial, layout)
        group_scale = gl.load(Scales + group * N + cols, cols < N, other=0).to(gl.float32)
        total += partial * group_scale[None, :]
    token_scale = gl.load(RowScale + rows, rows < M, other=1.0)
    total *= token_scale[:, None]
    if HAS_BIAS:
        bias = gl.load(Bias + cols, cols < N, other=0).to(gl.float32)
        total += bias[None, :]
    gl.store(Out + rows[:, None] * N + cols[None, :], total, (rows[:, None] < M) & (cols[None, :] < N))


def _validate_fp8_linear_input(x: torch.Tensor, weight_device: torch.device, k: int) -> None:
    if x.device.type != "cuda" or weight_device != x.device:
        raise ValueError("W4AFP8 needs activation and prepared weights on the same CUDA device.")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError("W4AFP8 supports FP16 and BF16 inputs.")
    if x.shape[-1] != k or k % 128:
        raise ValueError("W4AFP8 requires K divisible by 128 and matching the weight cache.")


def fp8_linear(x: torch.Tensor, weight_e4m3: torch.Tensor, scales: torch.Tensor,
               bias: torch.Tensor | None) -> torch.Tensor:
    """Run per-token E4M3 quantization and group-aware native FP8 MMA."""
    weight_rows, n = weight_e4m3.shape
    k = weight_rows * 8 if weight_e4m3.dtype == torch.int32 else weight_rows
    _validate_fp8_linear_input(x, weight_e4m3.device, k)
    shape = x.shape[:-1] + (n,)
    rows = x.numel() // k
    if rows == 0:
        return torch.empty(shape, device=x.device, dtype=x.dtype)
    x2 = x.contiguous().reshape(rows, k)
    q, row_scale = fp8_pack(x2)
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
        for i in range(8):
            out[i::8].copy_((((packed >> (4 * i)) & 15) - 8).float())
        return out
    with torch.cuda.device(packed.device):
        _, kernel = _kernel(packed.device)
        args = (packed.data_ptr(), out.data_ptr(), n, *packed.stride(), *out.stride())
        stream = torch.cuda.current_stream(packed.device).cuda_stream
        _check(driver.cuLaunchKernel(kernel, words, (n + 255) // 256, 1, 256, 1, 1, 0, stream, (args, _UNPACK_TYPES), 0))
    return out


def fp8_pack(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode CUDA [rows, K] with one E4M3 scale per row."""
    if IS_ROCM:
        raise NotImplementedError(_ROCM_UNSUPPORTED)
    if x.ndim != 2 or x.device.type != "cuda":
        raise ValueError("FP8 packing expects a CUDA [rows, K] tensor.")
    rows, k = x.shape
    q = torch.empty((rows, k), device=x.device, dtype=torch.float8_e4m3fn)
    row_scale = torch.empty((rows,), device=x.device, dtype=torch.float32)
    if rows and k:
        if driver is None or x.dtype not in _DTYPES or k > 32768 or torch.cuda.get_device_capability(x.device) < (8, 9):
            xf = x.float()
            scale = xf.abs().amax(-1) / 448.
            scale = torch.where(scale == 0, 1., scale)
            return (xf / scale[:, None]).clamp(-448, 448).to(q.dtype), scale
        x = x.contiguous()
        threads = 128 if k <= 2048 else 256 if k <= 8192 else 512 if k <= 16384 else 1024
        vec = 4 if k % 4 == 0 and x.data_ptr() % (4 * x.element_size()) == 0 else 1
        items = ((k + threads * vec - 1) // (threads * vec)) * vec
        with torch.cuda.device(x.device):
            _, kernel = _kernel(x.device, x.dtype, threads, items, vec)
            args = (x.data_ptr(), q.data_ptr(), row_scale.data_ptr(), k)
            stream = torch.cuda.current_stream(x.device).cuda_stream
            _check(driver.cuLaunchKernel(kernel, rows, 1, 1, threads, 1, 1, 0, stream, (args, _PACK_TYPES), 0))
    elif rows:
        row_scale.fill_(1.)
    return q, row_scale


def _validate_prepacked_fp8_input(
    q: torch.Tensor, row_scale: torch.Tensor, weight_device: torch.device, k: int,
    scales: torch.Tensor, bias: torch.Tensor | None,
) -> None:
    unsupported = native_fp8_gemm_error()
    if unsupported is not None:
        raise unsupported
    if q.dtype != torch.float8_e4m3fn or q.ndim != 2 or q.shape[1] != k:
        raise ValueError("FP8 operand has the wrong dtype or K dimension.")
    if (q.device.type != "cuda" or q.device != weight_device or
            q.device != row_scale.device or q.device != scales.device or
            (bias is not None and bias.device != q.device)):
        raise ValueError("FP8 codes, scales, weights, and bias must share one CUDA device.")
    if row_scale.shape != (q.shape[0],) or row_scale.dtype != torch.float32 or k % 128:
        raise ValueError("FP8 operand requires one FP32 scale per row and K divisible by 128.")


def fp8_linear_prepacked(q: torch.Tensor, row_scale: torch.Tensor,
                         weight_e4m3: torch.Tensor, scales: torch.Tensor,
                         bias: torch.Tensor | None, output_dtype: torch.dtype) -> torch.Tensor:
    """Consume encoded FP8 and E4M3 weights or centered GPTQ packed words."""
    weight_rows, n = weight_e4m3.shape
    packed_weight = weight_e4m3.dtype == torch.int32
    k = weight_rows * 8 if packed_weight else weight_rows
    _validate_prepacked_fp8_input(q, row_scale, weight_e4m3.device, k, scales, bias)
    rows = q.shape[0]
    output = torch.empty((rows, n), device=q.device, dtype=output_dtype)
    if not rows:
        return output
    # The GEMM addresses every operand with dense row or element offsets.
    q = q.contiguous()
    row_scale = row_scale.contiguous()
    weight_e4m3 = weight_e4m3.contiguous()
    scales = scales.contiguous()
    if bias is not None:
        bias = bias.contiguous()
    tile_n = 32 if n % 64 else 64
    with _launch_device(q.device):
        cutlass_grouped_fp8_gemm[(triton.cdiv(rows, 16), triton.cdiv(n, tile_n))](
            q, weight_e4m3, scales, row_scale, bias, output,
            rows, n, k, bias is not None, packed_weight, 16, tile_n, num_warps=4,
        )
    return output
