# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""W4AFP8 input quantization and native FP8 group products.

The E4M3 MMA path needs Ada Lovelace or newer (SM 8.9+). It is shared by the
FP8 lane of every W4A policy, including the GB10 mixed recipes.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from gptqmodel.utils.triton_jit import jit as triton_jit

from ...utils.rocm import IS_ROCM


# The grouped FP8 GEMM is written in Gluon and needs ``mma_v2``, which not every
# Triton build ships. The token quantizer above uses plain ``tl.jit`` and does
# not need Gluon, so import the Gluon pieces lazily: a consumer that only packs
# or quantizes activations still imports this module, and a caller that actually
# asks for the native FP8 GEMM gets a clear error instead of an import failure.
try:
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
    "W4A Triton kernels are CUDA-only: the FP8 GEMM is a Gluon `mma_v2` kernel "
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
        f"{getattr(triton, '__version__', 'unknown')}."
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


@triton_jit
def _to_e4m3_rn(value):
    """Round f32 to E4M3 with round-to-nearest-even on every architecture.

    Triton lowers a plain ``.to(tl.float8e4nv)`` on SM 8.9 to a lossy
    fp32 ->(rz) fp16 ->(rn) e4m3 pair, which mis-rounds values just above an
    e4m3 midpoint; SM 9.0+ gets the direct conversion. Emit the direct
    ``cvt.rn.satfinite.e4m3x2.f32`` (available since SM 8.9) so Ada matches
    the Torch oracle bit for bit.
    """
    return tl.inline_asm_elementwise(
        "cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1;",
        "=h,r,r",
        [value],
        dtype=tl.float8e4nv,
        is_pure=True,
        pack=2,
    )


@triton_jit
def _token_fp8_quant(X, Q, RowScale, K: tl.constexpr, BK: tl.constexpr):
    # rows * K can exceed 2^31 for a very large prefill batch; compute the row
    # offset in 64-bit so the load/store addresses do not wrap.
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BK)
    x = tl.load(X + row * K + k, k < K, other=0).to(tl.float32)
    # `tl.max` ignores NaN, so a NaN element leaves `amax` finite and the clamp
    # below turns the NaN quotient into a saturated finite code. Poison the row
    # scale instead so the NaN reaches the caller (the Torch reference
    # `fp8_token_qdq` rejects such a row) rather than a silent finite result.
    row_has_nan = tl.max((x != x).to(tl.int32), 0) > 0
    amax = tl.max(tl.abs(x), 0)
    # `amax / 448.0` can underflow to zero for tiny-but-finite rows, and
    # `div_rn(x, 0)` then returns NaN/Inf that the clamp folds into a wrong
    # saturated code.  Keep the same unscaled fallback as the Torch reference
    # (`fp8_token_qdq`) so both paths stay bit-exact.
    scale = amax / 448.0
    scale = tl.where(scale > 0, scale, 1.0)
    scale = tl.where(row_has_nan, float("nan"), scale)
    # Divide with the IEEE round-to-nearest instruction. Triton's plain `/`
    # may lower to the approximate reciprocal sequence, which is one ULP off
    # near an E4M3 midpoint and flips the code; `fp8_token_qdq`, the oracle
    # GPTQ replay calibrates against, divides in exact FP32. Keep the scale
    # itself as `amax / 448.0`: `div_rn` there would change the reference
    # scale and break equality instead.
    q = _to_e4m3_rn(tl.minimum(tl.maximum(tl.div_rn(x, scale), -448.0), 448.0))
    tl.store(Q + row * K + k, q, k < K)
    tl.store(RowScale + row, scale)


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


@triton_jit
def _unpack_int4_to_e4m3(Packed, Out, K: tl.constexpr, N: tl.constexpr,
                         BW: tl.constexpr, BN: tl.constexpr,
                         PACKED_ROW_STRIDE: tl.constexpr, PACKED_COL_STRIDE: tl.constexpr,
                         OUT_ROW_STRIDE: tl.constexpr, OUT_COL_STRIDE: tl.constexpr):
    """Expand packed GPTQ nibble words straight into E4M3.

    ``Packed`` is ``[K/8, N]`` int32 with eight codes per word, low nibble
    first. One program owns ``BW`` words x ``BN`` columns and writes the eight
    nibbles of those words in place of the word, so the packed int32 plane is
    read once and the E4M3 plane is written once. No intermediate plane is
    materialized, which is what the Torch path cannot avoid: shifting int32
    values allocates 4 B/weight per step and a ``uint8`` view still allocates
    1 B/weight intermediates.
    """
    word_row = tl.program_id(0) * BW + tl.arange(0, BW)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    words = tl.load(
        Packed + word_row[:, None] * PACKED_ROW_STRIDE + cols[None, :] * PACKED_COL_STRIDE,
        mask=(word_row[:, None] < K // 8) & (cols[None, :] < N),
        other=0,
    )
    codes_in_range = cols[None, :] < N
    for nibble in tl.static_range(8):
        centered = ((words >> (4 * nibble)) & 15).to(tl.float32) - 8.0
        row = word_row * 8 + nibble
        tl.store(
            Out + row[:, None] * OUT_ROW_STRIDE + cols[None, :] * OUT_COL_STRIDE,
            _to_e4m3_rn(centered),
            mask=(row[:, None] < K) & codes_in_range,
        )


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
    block_words = 16
    block_cols = 256 if n % 256 == 0 else (64 if n % 64 == 0 else 32)
    with _launch_device(packed.device):
        _unpack_int4_to_e4m3[(triton.cdiv(words, block_words), triton.cdiv(n, block_cols))](
            packed, out, k, n, block_words, block_cols,
            packed.stride(0), packed.stride(1), out.stride(0), out.stride(1), num_warps=4,
        )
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
    if rows:
        with _launch_device(x.device):
            _token_fp8_quant[(rows,)](x.contiguous(), q, row_scale, k, triton.next_power_of_2(k), num_warps=4)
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
