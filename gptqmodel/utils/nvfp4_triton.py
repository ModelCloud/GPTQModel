# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
#
# Fused W*A16 CUDA and Triton GEMMs for fine-grained checkpoint formats.
#
# Both kernels decode the weight tile inside the K loop and never materialize a
# dense weight: a 4-bit NVFP4 expert stays 4 bits wide in VRAM, and an MXFP8
# expert stays 8 bits wide.  Activations stay in the model dtype and the dot
# accumulates in FP32. Eager CUDA uses tensor cores on SM89+ for small
# batches. Triton covers larger workloads, compile and other devices.
#
# NVFP4 (OCP / NVIDIA ModelOpt, `quant_algo: NVFP4`):
#   value = e2m1(code) * e4m3(block_scale) * global_scale
#   two codes per byte, the even column in the low nibble, one E4M3 scale per
#   16 contiguous columns, one FP32 scale per tensor.
# MXFP8 (OCP MX):
#   value = e4m3(value_byte) * 2 ** (e8m0_scale - 127)
#   one byte per value, one E8M0 scale per 32 contiguous columns.
#
# The E4M3 block scale is applied to the decoded tile and the FP32 global scale
# to the FP32 accumulator, so a group's scale is rounded once per weight element
# and the global factor is rounded once per output element. The global scale is
# read from device memory inside the kernel: a checkpoint stores it as a tensor
# and copying it to the host every forward would synchronize the device.

from __future__ import annotations

from functools import lru_cache
from typing import Optional

import torch

from . import nvfp4_cuda
from .logger import setup_logger
from .macaq_triton import _launch_device
from .rocm import IS_ROCM


log = setup_logger()

try:  # pragma: no cover - import availability is environment dependent
    import triton
    import triton.language as tl

    from .triton_jit import jit as triton_jit
    TRITON_AVAILABLE = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    TRITON_AVAILABLE = False

NVFP4_GROUP = 16
MXFP8_GROUP = 32

#: Row-tile budget for the portable reference decoders below.  Both decoders
#: return a full FP32 dense matrix, which is the unavoidable output, but their
#: per-element scratch (int64 code planes, expanded scale planes and the
#: interleaved nibble stack) does not need to cover the whole matrix at once.
_DEQUANT_SCRATCH_BYTES = 16 * 1024 * 1024


def scaled_wxa16_available(device=None) -> bool:
    """Whether NVFP4 and MXFP8 both support fused FP16/BF16 decode."""

    if not torch.cuda.is_available():
        return False
    try:
        target = torch.device("cuda" if device is None else device)
    except (TypeError, ValueError, RuntimeError):
        return False
    if target.type != "cuda":
        return False
    # Dynamo cannot trace the non-Tensor ``device_count()`` result. Only an
    # indexed device needs that bounds check, and a CUDA tensor's own device is
    # already valid while tracing. Keep the check for direct eager callers that
    # may pass an invalid device index explicitly.
    if target.index is not None and not torch.compiler.is_compiling():
        if not 0 <= target.index < torch.cuda.device_count():
            return False
    return TRITON_AVAILABLE or (not torch.compiler.is_compiling() and nvfp4_cuda.gemm_supported(target))


def scaled_wxa16_available_for(x: torch.Tensor) -> bool:
    """Check the activation dtype before selecting fused expert decode."""
    return (TRITON_AVAILABLE or x.dtype in (torch.float16, torch.bfloat16)) and scaled_wxa16_available(x.device)


def nvfp4_w4a16_available(device=None) -> bool:
    """Whether the fused NVFP4 W4A16 GEMM can run on ``device``."""

    return scaled_wxa16_available(device)


def mxfp8_w8a16_available(device=None) -> bool:
    """Whether the fused MXFP8 W8A16 GEMM can run on ``device``."""

    return scaled_wxa16_available(device)


if TRITON_AVAILABLE:

    @triton_jit
    def _decode_e2m1(codes):
        """E2M1 nibble codes (0-15) -> float32 magnitudes with sign."""

        magnitude = codes & 7
        value = tl.where(
            magnitude < 4,
            magnitude.to(tl.float32) * 0.5,
            tl.where(
                magnitude == 4,
                2.0,
                tl.where(magnitude == 5, 3.0, tl.where(magnitude == 6, 4.0, 6.0)),
            ),
        )
        return tl.where((codes & 8) != 0, -value, value)

    @triton_jit
    def _decode_e4m3(byte):
        """E4M3 (OCP `fn`, no infinities) byte -> float32."""

        raw = byte.to(tl.int32)
        exponent = (raw >> 3) & 15
        mantissa = (raw & 7).to(tl.float32)
        # 0x7F/0xFF are the format's NaNs; every other byte is finite.
        value = tl.where(
            exponent == 0,
            mantissa * 0.001953125,  # 2 ** -9
            (1.0 + mantissa * 0.125) * tl.exp2(exponent.to(tl.float32) - 7.0),
        )
        value = tl.where((raw & 127) == 127, float("nan"), value)
        return tl.where((raw & 128) != 0, -value, value)

    @triton_jit
    def _nvfp4_wide_tile(
        a_ptr, b_ptr, bsc_ptr, bias_ptr, gs_ptr, K,
        offs_m, offs_n, m_mask, n_mask, stride_am, stride_bn, stride_bsn, stride_bias,
        HAS_BIAS: tl.constexpr, CLAMP_ZERO_BLOCK_SCALES: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        """Recover an exceptional tile's range through the global scale and bias."""
        acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float64)
        for column in range(K):
            activation = tl.load(a_ptr + offs_m * stride_am + column, mask=m_mask, other=0.0)
            packed = tl.load(b_ptr + offs_n * stride_bn + column // 2, mask=n_mask, other=0)
            scales = tl.load(bsc_ptr + offs_n * stride_bsn + column // 16, mask=n_mask, other=0)
            if CLAMP_ZERO_BLOCK_SCALES:
                scales = tl.maximum(scales, 1)
            code = (packed >> ((column % 2) * 4)) & 15
            values = _decode_e2m1(code).to(tl.float64) * _decode_e4m3(scales).to(tl.float64)
            acc += activation[:, None].to(tl.float64) * values[None, :]
        acc *= tl.load(gs_ptr).to(tl.float64)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n * stride_bias, mask=n_mask, other=0).to(tl.float64)
            acc += bias[None, :]
        return acc


    @triton_jit
    def _nvfp4_w4a16_kernel(
        a_ptr, b_ptr, bsc_ptr, c_ptr, bias_ptr, gs_ptr, M, N, K,
        stride_am, stride_bn, stride_bsn, stride_cm, stride_bias,
        HAS_BIAS: tl.constexpr, CLAMP_ZERO_BLOCK_SCALES: tl.constexpr,
        WIDE: tl.constexpr, REPAIR: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        m_mask = offs_m < M
        n_mask = offs_n < N

        # Reuse this launch on ROCm and devices without the native wide kernel.
        if WIDE:
            c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :]
            valid = m_mask[:, None] & n_mask[None, :]
            if REPAIR:
                current = tl.load(c_ptrs, mask=valid, other=0.)
                valid = valid & ~(tl.abs(current) <= 3.4028234663852886e38)
                if tl.sum(tl.sum(valid.to(tl.int32), 1), 0) == 0:
                    return
            result = _nvfp4_wide_tile(
                a_ptr, b_ptr, bsc_ptr, bias_ptr, gs_ptr, K,
                offs_m, offs_n, m_mask, n_mask, stride_am, stride_bn, stride_bsn, stride_bias,
                HAS_BIAS, CLAMP_ZERO_BLOCK_SCALES, BLOCK_M, BLOCK_N,
            )
            tl.store(c_ptrs, result.to(c_ptr.dtype.element_ty), mask=valid)
            return

        offs_ka = tl.arange(0, BLOCK_K)
        offs_kb = tl.arange(0, BLOCK_K // 2)
        offs_ks = tl.arange(0, BLOCK_K // 16)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_ka[None, :]
        b_ptrs = b_ptr + offs_n[:, None] * stride_bn + offs_kb[None, :]
        bsc_ptrs = bsc_ptr + offs_n[:, None] * stride_bsn + offs_ks[None, :]

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for block in range(0, tl.cdiv(K, BLOCK_K)):
            a_mask = m_mask[:, None] & (block * BLOCK_K + offs_ka < K)[None, :]
            b_mask = n_mask[:, None] & (block * (BLOCK_K // 2) + offs_kb < K // 2)[None, :]
            s_mask = n_mask[:, None] & (block * (BLOCK_K // 16) + offs_ks < K // 16)[None, :]
            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            packed = tl.load(b_ptrs, mask=b_mask, other=0)
            scales = tl.load(bsc_ptrs, mask=s_mask, other=0)
            if CLAMP_ZERO_BLOCK_SCALES:
                scales = tl.maximum(scales, 1)
            # Even column in the low nibble, following column in the high one.
            codes = tl.interleave(packed & 15, packed >> 4)
            weight = _decode_e2m1(codes)
            weight = tl.reshape(weight, (BLOCK_N, BLOCK_K // 16, 16))
            weight = weight * tl.expand_dims(_decode_e4m3(scales), 2)
            weight = tl.reshape(weight, (BLOCK_N, BLOCK_K)).to(a.dtype)
            acc = tl.dot(a, tl.trans(weight), acc)
            a_ptrs += BLOCK_K
            b_ptrs += BLOCK_K // 2
            bsc_ptrs += BLOCK_K // 16

        acc = acc * tl.load(gs_ptr).to(tl.float32)
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0).to(tl.float32)
            acc = acc + bias[None, :]
        invalid = ~(tl.abs(acc) <= 3.4028234663852886e38) & m_mask[:, None] & n_mask[None, :]
        if tl.sum(tl.sum(invalid.to(tl.int32), 1), 0) > 0:
            acc = _nvfp4_wide_tile(
                a_ptr, b_ptr, bsc_ptr, bias_ptr, gs_ptr, K,
                offs_m, offs_n, m_mask, n_mask, stride_am, stride_bn, stride_bsn, 1,
                HAS_BIAS, CLAMP_ZERO_BLOCK_SCALES, BLOCK_M, BLOCK_N,
            ).to(tl.float32)
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :]
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])

    @triton_jit
    def _decode_e8m0(byte):
        # Byte 0 is 2**-127, a binary32 subnormal that exp2.approx flushes.
        normal = byte.to(tl.int32) << 23
        bits = tl.where(byte == 0, 0x00400000, tl.where(byte == 255, 0x7FC00000, normal))
        return bits.to(tl.float32, bitcast=True)


    @triton_jit
    def _mxfp8_wide_store(
        a_ptr, b_ptr, bsc_ptr, c_ptr, bias_ptr, M, N, K,
        stride_am, stride_bn, stride_bsn, stride_cm,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, WIDE_N: tl.constexpr,
    ):
        offs_m = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        m_mask = offs_m < M
        for chunk in range(0, BLOCK_N // WIDE_N):
            offs_n = (
                tl.program_id(1) * BLOCK_N + chunk * WIDE_N + tl.arange(0, WIDE_N)
            ).to(tl.int64)
            n_mask = offs_n < N
            acc = tl.zeros((BLOCK_M, WIDE_N), tl.float64)
            for column in range(K):
                activation = tl.load(
                    a_ptr + offs_m * stride_am + column, mask=m_mask, other=0.0
                )
                raw = tl.load(
                    b_ptr + offs_n * stride_bn + column, mask=n_mask, other=0
                )
                scales = tl.load(
                    bsc_ptr + offs_n * stride_bsn + column // 32,
                    mask=n_mask,
                    other=127,
                )
                weight = (
                    _decode_e4m3(raw).to(tl.float64)
                    * _decode_e8m0(scales).to(tl.float64)
                )
                acc += activation[:, None].to(tl.float64) * weight[None, :]
            if HAS_BIAS:
                bias = tl.load(
                    bias_ptr + offs_n, mask=n_mask, other=0
                ).to(tl.float64)
                acc += bias[None, :]
            c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :]
            tl.store(
                c_ptrs,
                acc.to(c_ptr.dtype.element_ty),
                mask=m_mask[:, None] & n_mask[None, :],
            )


    @triton_jit
    def _mxfp8_w8a16_kernel(
        a_ptr, b_ptr, bsc_ptr, c_ptr, bias_ptr, M, N, K,
        stride_am, stride_bn, stride_bsn, stride_cm,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        WIDE_N: tl.constexpr, SCAN_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = (pid_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = (pid_n * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
        m_mask = offs_m < M
        n_mask = offs_n < N

        offs_ka = tl.arange(0, BLOCK_K)
        offs_ks = tl.arange(0, BLOCK_K // 32)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_ka[None, :]
        b_ptrs = b_ptr + offs_n[:, None] * stride_bn + offs_ka[None, :]
        bsc_ptrs = bsc_ptr + offs_n[:, None] * stride_bsn + offs_ks[None, :]

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        FP16: tl.constexpr = a_ptr.dtype.element_ty == tl.float16
        BF16: tl.constexpr = a_ptr.dtype.element_ty == tl.bfloat16
        # These scale ranges keep every finite E4M3 value exact in the dot
        # operand dtype. The upper bound also excludes the NaN byte 255.
        MIN_SCALE: tl.constexpr = 112 if FP16 else (3 if BF16 else 0)
        MAX_SCALE: tl.constexpr = 134 if FP16 else 246
        offs_ks_scan = tl.arange(0, SCAN_K)
        # Keep only the accumulated verdict live across scan iterations.
        needs_wide = False
        for block in range(0, tl.cdiv(K, 32 * SCAN_K)):
            s_mask = n_mask[:, None] & (block * SCAN_K + offs_ks_scan < K // 32)[None, :]
            exponents = tl.load(
                bsc_ptr
                + offs_n[:, None] * stride_bsn
                + block * SCAN_K
                + offs_ks_scan[None, :],
                mask=s_mask,
                other=127,
            )
            invalid_scale = (exponents < MIN_SCALE) | (exponents > MAX_SCALE)
            needs_wide |= tl.max(invalid_scale.to(tl.int32)) != 0

        if not needs_wide:
            for block in range(0, tl.cdiv(K, BLOCK_K)):
                a_mask = m_mask[:, None] & (block * BLOCK_K + offs_ka < K)[None, :]
                s_mask = n_mask[:, None] & (block * (BLOCK_K // 32) + offs_ks < K // 32)[None, :]
                a = tl.load(a_ptrs, mask=a_mask, other=0.0)
                raw = tl.load(b_ptrs, mask=n_mask[:, None] & (block * BLOCK_K + offs_ka < K)[None, :], other=0)
                exponents = tl.load(bsc_ptrs, mask=s_mask, other=127)
                weight = _decode_e4m3(raw)
                factor = _decode_e8m0(exponents)
                weight = tl.reshape(weight, (BLOCK_N, BLOCK_K // 32, 32))
                weight = weight * tl.expand_dims(factor, 2)
                weight = tl.reshape(weight, (BLOCK_N, BLOCK_K)).to(a.dtype)
                acc = tl.dot(a, tl.trans(weight), acc)
                a_ptrs += BLOCK_K
                b_ptrs += BLOCK_K
                bsc_ptrs += BLOCK_K // 32

            if HAS_BIAS:
                bias = tl.load(bias_ptr + offs_n, mask=n_mask, other=0).to(tl.float32)
                acc = acc + bias[None, :]
            output_mask = m_mask[:, None] & n_mask[None, :]
            if not FP16:
                # Even exactly decoded weights can overflow the FP32 dot.
                # Retry before output rounding so later terms or bias can cancel it.
                invalid = ~(tl.abs(acc) <= 3.4028234663852886e38) & output_mask
                needs_wide = tl.max(tl.max(invalid.to(tl.int32), 1), 0) != 0
            if not needs_wide:
                c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :]
                tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=output_mask)

        if needs_wide:
            _mxfp8_wide_store(
                a_ptr, b_ptr, bsc_ptr, c_ptr, bias_ptr, M, N, K,
                stride_am, stride_bn, stride_bsn, stride_cm,
                HAS_BIAS, BLOCK_M, BLOCK_N, WIDE_N,
            )




@lru_cache(maxsize=64)
def _pick_tiles(rows: int, n: int, k: int) -> tuple[int, int, int, int, int]:
    """Measured launch tiles for the fused decode GEMMs.

    Decode-sized calls prefer many narrow N tiles so the grid fills the
    device. Prefill-sized calls use a wider K tile and, on NVIDIA, one
    128-wide N tile for small projections. The ROCm policy uses 64-wide
    M/N/K tiles, which stay inside RDNA4's 64 KiB shared-memory limit.
    """

    if rows <= 32:
        if IS_ROCM:
            block_m, block_n, block_k = 16, 16, 128
            num_warps, num_stages = 4, 2
        elif n <= 256:
            block_m, block_n, block_k = 16, 64, 64
            num_warps, num_stages = 4, 3
        elif k > 2048:
            block_m, block_n, block_k = 16, 16, 256
            num_warps, num_stages = 4, 3
        else:
            block_m, block_n, block_k = 16, 16, 128
            num_warps, num_stages = 4, 2
    elif IS_ROCM:
        block_m, block_n, block_k = 64, 64, 64
        num_warps, num_stages = 4, 3
    else:
        block_m, block_k = 32, 128
        if n <= 1024 and k <= 1024:
            block_n, num_warps, num_stages = 128, 8, 3
        else:
            block_n, num_warps = 64, 4
            num_stages = 4 if k > 1024 else 3
    while block_k > 32 and (block_k > k or k % block_k):
        block_k //= 2
    return block_m, block_n, block_k, num_warps, num_stages


def _as_global_scale(value) -> float:
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError("NVFP4: the global scale must be a scalar.")
        return float(value.detach().float().cpu())
    return float(value)


def dequant_nvfp4(
    packed: torch.Tensor,
    scales: torch.Tensor,
    global_scale=1.0,
) -> torch.Tensor:
    """Torch reference decode of a ModelOpt NVFP4 matrix, in float32."""

    rows, half_k = packed.shape
    k = half_k * 2
    scale = _as_global_scale(global_scale)
    out = torch.empty((rows, k), dtype=torch.float32, device=packed.device)
    if rows == 0 or k == 0:
        return out
    if k % NVFP4_GROUP:
        raise ValueError(f"NVFP4: K must be a multiple of the {NVFP4_GROUP}-wide group.")

    # One table lookup expands a packed byte into its two decoded columns,
    # avoiding a full int64 code plane and a separate magnitude/sign product.
    nibble_values = torch.tensor(
        [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ],
        device=packed.device,
        dtype=torch.float32,
    )
    byte_index = torch.arange(256, device=packed.device)
    byte_table = torch.stack(
        [nibble_values[byte_index & 15], nibble_values[byte_index >> 4]],
        dim=1,
    )
    block = scales.to(torch.float32)[:rows, : k // NVFP4_GROUP]
    chunk_rows = max(1, _DEQUANT_SCRATCH_BYTES // max(1, k * 4))
    needs_grad = block.requires_grad
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        count = stop - start
        indices = packed[start:stop].reshape(-1).to(torch.int32)
        if needs_grad:
            chunk = torch.index_select(byte_table, 0, indices).view(
                count, k // NVFP4_GROUP, NVFP4_GROUP
            )
            chunk.mul_(block[start:stop, :, None])
            chunk.mul_(scale)
            out[start:stop].copy_(chunk.reshape(count, k))
        else:
            out_chunk = out[start:stop]
            torch.index_select(byte_table, 0, indices, out=out_chunk.view(-1, 2))
            out_chunk.view(count, k // NVFP4_GROUP, NVFP4_GROUP).mul_(
                block[start:stop, :, None]
            )
            out_chunk.mul_(scale)
    return out


def dequant_mxfp8(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Torch reference decode of an OCP MXFP8 matrix, in float32."""

    rows, k = weight.shape
    out = torch.empty((rows, k), dtype=torch.float32, device=weight.device)
    if rows == 0 or k == 0:
        return out
    if k % MXFP8_GROUP:
        raise ValueError(f"MXFP8: K must be a multiple of the {MXFP8_GROUP}-wide group.")
    byte = scales.view(torch.uint8)[:rows, : k // MXFP8_GROUP]
    chunk_rows = max(1, _DEQUANT_SCRATCH_BYTES // max(1, k * 4))
    for start in range(0, rows, chunk_rows):
        stop = min(rows, start + chunk_rows)
        count = stop - start
        out_chunk = out[start:stop]
        out_chunk.copy_(weight[start:stop])
        byte_chunk = byte[start:stop].to(torch.float32)
        factor = torch.where(
            byte_chunk == 255.0,
            torch.full_like(byte_chunk, float("nan")),
            torch.exp2(byte_chunk - 127.0),
        )
        out_chunk.view(count, k // MXFP8_GROUP, MXFP8_GROUP).mul_(factor[:, :, None])
    return out


def nvfp4_w4a16_linear(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scales: torch.Tensor,
    global_scale=1.0,
    *,
    bias: Optional[torch.Tensor] = None,
    clamp_zero_block_scales: bool = False,
    out_dtype: Optional[torch.dtype] = None,
    block_m: Optional[int] = None,
    block_n: Optional[int] = None,
    block_k: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
) -> torch.Tensor:
    """``x @ W^T`` for packed NVFP4 ``W`` and full-precision ``x``.

    ``w_packed`` is ``[N, K // 2]`` uint8 and ``w_scales`` ``[N, K // 16]``
    E4M3 bytes (float8 or uint8 view).  ``global_scale`` is the per-tensor FP32
    decode factor, applied to the FP32 accumulator.  A tensor keeps the factor
    on the device; a Python number is staged once for compatibility.  The
    weight is decoded one K tile at a time and never materialized, so a 4-bit
    expert keeps its 4-bit footprint for the whole forward.

    Set `clamp_zero_block_scales` for GPT-QModel NVFP4 checkpoints, which
    decode scale byte 0 as byte 1. ModelOpt callers use raw E4M3 semantics.
    """

    rows = x.numel() // x.shape[-1]
    wide_bias = bias is not None and bias.dtype == torch.float64
    native_wide = (
        wide_bias and (out_dtype or x.dtype) in (torch.float16, torch.bfloat16, torch.float32)
        and not torch.compiler.is_compiling() and nvfp4_cuda.supported(x.device)
    )
    # One warp handles a 16x16 output tile. Larger prefills benefit from
    # Triton's multi-warp weight reuse when that backend is installed.
    gemm = (
        not wide_bias and (out_dtype or x.dtype) in (torch.float16, torch.bfloat16)
        and not torch.compiler.is_compiling()
        and (not TRITON_AVAILABLE or (
            rows <= 16 and all(v is None for v in (block_m, block_n, block_k, num_warps, num_stages))
        ))
        and nvfp4_cuda.gemm_supported(x.device)
    )
    if not TRITON_AVAILABLE and not (native_wide or gemm):
        raise RuntimeError("NVFP4: Triton is not available.")
    if w_packed.dtype != torch.uint8 or w_packed.ndim != 2:
        raise ValueError("NVFP4: packed weights must be a 2-D uint8 tensor.")
    k = w_packed.shape[1] * 2
    if x.shape[-1] != k:
        raise ValueError(f"NVFP4: activation width {x.shape[-1]} does not match K={k}.")
    if k % NVFP4_GROUP:
        raise ValueError("NVFP4: K must be a multiple of the 16-wide group.")
    if w_scales.shape[0] != w_packed.shape[0] or w_scales.shape[1] < k // NVFP4_GROUP:
        raise ValueError("NVFP4: one E4M3 block scale per 16 columns is required.")
    if bias is not None and bias.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
    ):
        raise ValueError(
            "NVFP4: bias must be float16, bfloat16, float32, or float64; "
            f"got {bias.dtype}."
        )

    out_dtype = out_dtype or x.dtype
    lead = x.shape[:-1]
    if x.dtype is out_dtype and x.is_contiguous():
        x2 = x.view(rows, k)
    else:
        x2 = x.reshape(rows, k).to(out_dtype)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
    weight = w_packed if w_packed.is_contiguous() else w_packed.contiguous()
    if w_scales.dtype is torch.uint8 and w_scales.is_contiguous():
        scales = w_scales
    else:
        scales = w_scales.view(torch.uint8).contiguous()
    n = weight.shape[0]

    default_m, default_n, default_k, default_warps, default_stages = _pick_tiles(rows, n, k)
    block_m = block_m or default_m
    block_n = block_n or default_n
    block_k = block_k or default_k
    num_warps = num_warps or default_warps
    num_stages = num_stages or default_stages

    if torch.is_tensor(global_scale):
        if global_scale.numel() != 1:
            raise ValueError("NVFP4: the global scale must be a scalar.")
        if (
            global_scale.dtype is torch.float32
            and global_scale.device == x.device
            and global_scale.is_contiguous()
        ):
            global_scale_tensor = global_scale.reshape(())
        else:
            global_scale_tensor = (
                global_scale.detach().to(device=x.device, dtype=torch.float32).reshape(())
            )
            if not global_scale_tensor.is_contiguous():
                global_scale_tensor = global_scale_tensor.contiguous()
    else:
        global_scale_tensor = torch.tensor(
            float(global_scale), device=x.device, dtype=torch.float32
        )

    out = torch.empty(rows, n, device=x.device, dtype=out_dtype)
    if bias is None:
        bias_tensor = scales
    elif bias.is_contiguous():
        bias_tensor = bias
    else:
        bias_tensor = bias.contiguous()
    if native_wide or gemm:
        nvfp4_cuda.linear(
            x2, weight, scales, global_scale_tensor, bias_tensor if bias is not None else None, out,
            repair=False, gemm=gemm, clamp=clamp_zero_block_scales,
        )
    else:
        if wide_bias:
            block_m = min(block_m, 16)
            block_n = min(block_n, 32)
        grid = ((rows + block_m - 1) // block_m, (n + block_n - 1) // block_n)
        with _launch_device(x.device):
            _nvfp4_w4a16_kernel[grid](
                x2, weight, scales, out, bias_tensor, global_scale_tensor, rows, n, k,
                x2.stride(0), weight.stride(0), scales.stride(0), out.stride(0), 1,
                HAS_BIAS=bias is not None, WIDE=wide_bias, REPAIR=False,
                CLAMP_ZERO_BLOCK_SCALES=clamp_zero_block_scales,
                BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
                num_warps=num_warps, num_stages=num_stages,
            )
    return out.reshape(*lead, n)


def nvfp4_repair_portable_range(
    x: torch.Tensor, w_packed: torch.Tensor, w_scales: torch.Tensor,
    global_scale: torch.Tensor, bias: Optional[torch.Tensor], output: torch.Tensor,
) -> None:
    """Recompute nonfinite FP32 outputs in place without a host readback."""
    n, k = w_packed.shape[0], x.shape[-1]
    x2 = x.reshape(-1, k).contiguous()
    output2 = output.reshape(-1, n)
    if not torch.compiler.is_compiling() and nvfp4_cuda.supported(x.device):
        nvfp4_cuda.wide(x2, w_packed, w_scales, global_scale, bias, output2, repair=True, clamp=True)
        return
    block_n = 64
    with _launch_device(x.device):
        _nvfp4_w4a16_kernel[(x2.shape[0], triton.cdiv(n, block_n))](
            x2, w_packed, w_scales, output2, bias if bias is not None else output2, global_scale,
            x2.shape[0], n, k, x2.stride(0), w_packed.stride(0), w_scales.stride(0), output2.stride(0),
            bias.stride(0) if bias is not None else 0,
            HAS_BIAS=bias is not None, CLAMP_ZERO_BLOCK_SCALES=True, WIDE=True, REPAIR=True,
            BLOCK_M=1, BLOCK_N=block_n, BLOCK_K=16, num_warps=2,
        )


def mxfp8_w8a16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    w_scales: torch.Tensor,
    *,
    bias: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    block_m: Optional[int] = None,
    block_n: Optional[int] = None,
    block_k: Optional[int] = None,
    num_warps: Optional[int] = None,
    num_stages: Optional[int] = None,
) -> torch.Tensor:
    """``x @ W^T`` for an MXFP8 ``W`` with full-precision ``x``."""

    if weight.ndim != 2:
        raise ValueError("MXFP8: weights must be a 2-D tensor.")
    rows = x.numel() // x.shape[-1]
    # On GB10 native decode wins through 32 MiB of E4M3 weights. Larger
    # weights and prefill benefit from Triton's multi-warp reuse.
    gemm = (
        (out_dtype or x.dtype) in (torch.float16, torch.bfloat16)
        and (bias is None or bias.dtype in (torch.float16, torch.bfloat16, torch.float32))
        and not torch.compiler.is_compiling()
        and (not TRITON_AVAILABLE or (
            rows <= 16 and weight.numel() <= 32 * 1024 * 1024
            and all(v is None for v in (block_m, block_n, block_k, num_warps, num_stages))
        ))
        and nvfp4_cuda.gemm_supported(x.device)
    )
    if not TRITON_AVAILABLE and not gemm:
        raise RuntimeError("MXFP8: Triton is not available.")
    k = weight.shape[1]
    if x.shape[-1] != k:
        raise ValueError(f"MXFP8: activation width {x.shape[-1]} does not match K={k}.")
    if k % MXFP8_GROUP:
        raise ValueError("MXFP8: K must be a multiple of the 32-wide group.")
    if w_scales.shape[0] != weight.shape[0] or w_scales.shape[1] < k // MXFP8_GROUP:
        raise ValueError("MXFP8: one E8M0 scale per 32 columns is required.")

    out_dtype = out_dtype or x.dtype
    lead = x.shape[:-1]
    x2 = x.reshape(rows, k).to(out_dtype)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    raw = weight.view(torch.uint8).contiguous()
    scales = w_scales.view(torch.uint8).contiguous()
    n = raw.shape[0]
    if gemm:
        out = torch.empty(rows, n, device=x.device, dtype=out_dtype)
        nvfp4_cuda.linear(x2, raw, scales, None, bias, out, repair=False, clamp=False, gemm=True, mxfp8=True)
        return out.reshape(*lead, n)

    default_m, default_n, default_k, default_warps, default_stages = _pick_tiles(rows, n, k)
    block_m = block_m or default_m
    block_n = block_n or default_n
    block_k = block_k or default_k
    num_warps = num_warps or default_warps
    num_stages = num_stages or default_stages

    out = torch.empty(rows, n, device=x.device, dtype=out_dtype)
    bias_tensor = bias.contiguous() if bias is not None else scales
    grid = (triton.cdiv(rows, block_m), triton.cdiv(n, block_n))
    scale_groups = max(1, k // MXFP8_GROUP)
    next_power = 1 << max(0, (scale_groups - 1).bit_length())
    # Decode favors fewer scan iterations; prefill keeps the scan tile narrow.
    scan_k = min(next_power, 32 if rows <= 32 else 16)
    with _launch_device(x.device):
        _mxfp8_w8a16_kernel[grid](
            x2, raw, scales, out, bias_tensor, rows, n, k,
            x2.stride(0), raw.stride(0), scales.stride(0), out.stride(0),
            HAS_BIAS=bias is not None,
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
            WIDE_N=min(block_n, 8), SCAN_K=scan_k,
            num_warps=num_warps, num_stages=num_stages,
        )
    return out.reshape(*lead, n)


__all__ = [
    "MXFP8_GROUP",
    "NVFP4_GROUP",
    "TRITON_AVAILABLE",
    "dequant_mxfp8",
    "dequant_nvfp4",
    "mxfp8_w8a16_available",
    "mxfp8_w8a16_linear",
    "nvfp4_w4a16_available",
    "nvfp4_w4a16_linear",
    "scaled_wxa16_available",
    "scaled_wxa16_available_for",
]
