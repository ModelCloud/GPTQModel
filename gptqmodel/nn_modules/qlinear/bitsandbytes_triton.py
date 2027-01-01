# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Triton kernels for bitsandbytes 4-bit (NF4/FP4) inference on ROCm/RDNA.

bitsandbytes ships CUDA kernels and, since 0.49, a HIP build. The HIP 4-bit
GEMM is tuned for CDNA-style wave64 execution: measured on gfx1201 it is
2.4x-6.3x slower than the fused kernel below for ``M >= 16`` (e.g. 324 us vs
61 us at K=N=4096, M=16; 999 us vs 159 us at K=4096, N=11008). Below that
threshold bitsandbytes' own GEMV is the faster path and is kept.

These kernels dequantize the packed NF4/FP4 codes inside the matmul, so no
dense weight buffer is ever written and the packed weights are read once.

Packed layout (verified against ``bitsandbytes.functional.quantize_4bit`` and
``dequantize_4bit`` for NF4/FP4, block sizes 32/64/128, with and without
``compress_statistics``): the row-major flattening of ``(N, K)`` stores element
``i`` in byte ``i // 2``, with the **even** element in the high nibble and the
odd element in the low nibble. ``absmax`` is indexed by
``(n * K + k) // block_size``. When ``compress_statistics`` is set the stored
``absmax`` is itself blockwise quantized. The fused Triton GEMM reads the
``uint8`` block index, nested codebook, nested scale and offset directly in
its K loop, loading one scale per block when the row width and K tile align.
The standalone CUDA decode path also reads standard compressed metadata
directly and accepts a uniform packed-byte stride; the portable fallback
gathers nested codes then broadcasts scales in bounded chunks.

Measured on an AMD Radeon AI PRO R9700 (gfx1201, wave32, HIP 7.16.26385,
torch 2.16.0.dev20261025+rocm10.1, bitsandbytes 0.50.2, FP16, median of 50
iterations), fused kernel vs ``bnb.matmul_4bit``::

    K=N=2048   M=16 40.3us vs  95.4us (2.4x)   M=64 39.9us vs 130.9us (3.3x)
    K=N=4096   M=16 61.2us vs 324.6us (5.3x)   M=64 102.6us vs 326.1us (3.2x)
    K=4096 N=11008 M=16 158.8us vs 999.2us (6.3x) M=64 285.8us vs 1004.8us (3.5x)

Ada (RTX 4090, SM 8.9) keeps bitsandbytes' native CUDA kernels by default:
they are cublas-backed and measured faster than this tile on every shape
tested, so the ``ada`` entry exists for the hardware-parity contract and for
forced A/B runs (``KernelConfig.bitsandbytes_triton=True``), not as the default.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

from gptqmodel.utils.triton_jit import jit as triton_jit

from ...utils.arch import tuning_family
from ...utils.rocm import IS_ROCM
from .bitsandbytes_cuda import (
    _absmax_fp32,
    _compressed_scale_metadata,
    dequantize_4bit,
)


class BnbGemmLaunch(NamedTuple):
    """Launch constants for the fused 4-bit GEMM on one architecture class."""

    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    #: Smallest row count at which the fused kernel beats the vendor path.
    min_m: int


#: ``rdna4`` was swept over ``(block_m, block_n, block_k)`` in
#: {16, 32, 64} x {16, 32} x {64, 128, 256} with warps {4, 8} and stages
#: {1, 2}; ``(32, 32, 128, 4, 1)`` had the lowest worst-case regret. ``ada``
#: mirrors the measured GPTQ small-M tile.
_BNB_GEMM_LAUNCH: dict[str, BnbGemmLaunch] = {
    "ada": BnbGemmLaunch(16, 16, 256, 4, 2, min_m=16),
    "rdna4": BnbGemmLaunch(32, 32, 128, 4, 1, min_m=16),
}

_DEFAULT_GEMM = BnbGemmLaunch(32, 32, 128, 4, 1, min_m=16)


def _family(device) -> str:
    if device is None:
        return "other"
    try:
        return tuning_family(device)
    except Exception:
        return "other"


def gemm_launch(device=None) -> BnbGemmLaunch:
    """Return the fused 4-bit GEMM tile for ``device``."""

    if device is None:
        return _DEFAULT_GEMM
    return _BNB_GEMM_LAUNCH.get(_family(device), _DEFAULT_GEMM)


def tuned_families() -> tuple[str, ...]:
    """Families with a measured tile (the hardware-parity contract)."""

    return tuple(sorted(_BNB_GEMM_LAUNCH))


def _uniform_flat_stride(tensor: torch.Tensor) -> Optional[int]:
    """Return the element stride for a flat stream view, or ``None``.

    The fused kernel reads flat packed bytes, scales, codebooks and bias.  A
    tensor that is contiguous or that differs from contiguous only by a
    uniform stride can be addressed without materializing a copy.
    """

    if tensor.numel() <= 1:
        return 1
    if tensor.is_contiguous():
        return 1
    if any(stride <= 0 for stride in tensor.stride()):
        return None
    base = None
    expected = None
    for dim in range(tensor.ndim - 1, -1, -1):
        if tensor.shape[dim] == 1:
            continue
        stride = tensor.stride(dim)
        if base is None:
            base = stride
            expected = stride * tensor.shape[dim]
        elif stride != expected:
            return None
        else:
            expected *= tensor.shape[dim]
    return base if base is not None else 1


def _flat_operand(tensor: torch.Tensor):
    """Pass a flat operand and its element stride without copying when possible."""

    tensor = tensor.resolve_neg()
    stride = _uniform_flat_stride(tensor)
    if stride is None:
        return tensor.reshape(-1).contiguous(), 1
    return tensor, stride


def _activation_view(x: torch.Tensor, in_features: int):
    """Return a two-dimensional activation view and its row/column strides."""

    x = x.resolve_neg()
    if x.ndim == 2 and x.shape[1] == in_features:
        view = x
    else:
        try:
            view = x.view(-1, in_features)
        except RuntimeError:
            view = x.reshape(-1, in_features).contiguous()
    if any(stride < 0 for stride in view.stride()):
        view = view.contiguous()
    return view, view.stride(0), view.stride(1)


def _codebook_view(quant_state, device):
    """Return the FP32 codebook and its flat stride without a needless copy."""

    code = getattr(quant_state, "code", None)
    if code is None:
        import bitsandbytes as bnb

        code = bnb.functional.get_4bit_type(quant_state.quant_type, device="cpu")
    if code.device != device or code.dtype != torch.float32:
        code = code.to(device=device, dtype=torch.float32)
    return _flat_operand(code)


def available_for(
    device=None,
    dtype: Optional[torch.dtype] = None,
    *,
    kernel=None,
) -> bool:
    """Return whether the Triton path is enabled for this device and dtype.

    Enabled on ROCm for a family with a measured tile. Elsewhere it is off
    unless ``KernelConfig.bitsandbytes_triton`` is set, because the vendor
    kernels are the measured winner on CUDA.

    ``kernel`` is the module's snapshotted policy. ``None`` keeps the
    process-wide fallback for callers that do not own a module.
    """

    if dtype is not None and dtype not in (torch.float16, torch.bfloat16):
        return False
    if kernel is None:
        from ...utils.kernel import get_kernel_config

        kernel = get_kernel_config()
    forced = kernel.bitsandbytes_triton
    if not forced and not IS_ROCM:
        return False
    return _family(device) in _BNB_GEMM_LAUNCH


def should_use(
    device=None,
    dtype: Optional[torch.dtype] = None,
    rows: int = 0,
    *,
    kernel=None,
) -> bool:
    """Return whether a forward with ``rows`` rows should use the fused kernel."""

    if rows < gemm_launch(device).min_m:
        return False
    return available_for(device, dtype, kernel=kernel)


@triton_jit
def _bnb_4bit_gemm_kernel(
    x_ptr, q_ptr, am_ptr, code_ptr, bias_ptr, out_ptr, m,
    nested_code_ptr, nested_scale_ptr, offset_ptr,
    stride_xm: tl.constexpr, stride_xk: tl.constexpr,
    q_stride: tl.constexpr, code_stride: tl.constexpr, bias_stride: tl.constexpr,
    absmax_stride: tl.constexpr,
    nested_code_stride: tl.constexpr, nested_scale_stride: tl.constexpr,
    K: tl.constexpr, N: tl.constexpr, BS: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    HAS_BIAS: tl.constexpr, COMPRESSED: tl.constexpr,
    NESTED_BS: tl.constexpr, AM_BLOCKS: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    # Rows index the whole activation and output. A long prefill can make
    # ``rows * K`` or ``rows * N`` exceed 2^31 elements, so the row offset is
    # computed in 64-bit; a 32-bit product wraps the address.
    rows64 = rows.to(tl.int64)
    mmask = rows < m
    nmask = cols < N
    kk = tl.arange(0, BK)
    half = tl.arange(0, BK // 2)
    acc = tl.zeros((BM, BN), tl.float32)
    acc_dtype = x_ptr.dtype.element_ty
    if COMPRESSED:
        offset = tl.load(offset_ptr)

    for k0 in range(0, K, BK):
        ks = k0 + kk
        kvalid = ks < K
        # Even element -> high nibble, odd element -> low nibble.
        packed = tl.load(
            q_ptr + ((cols[:, None] * K + k0) // 2 + half[None, :]) * q_stride,
            mask=nmask[:, None] & ((k0 + 2 * half)[None, :] < K),
            other=0,
        )
        hi = ((packed >> 4) & 0xF).to(tl.int32)
        lo = (packed & 0xF).to(tl.int32)
        if K % 2:
            # For odd K, alternate rows begin in the low nibble of a byte.
            # Their next code is the high nibble of the following byte.
            odd_row = ((cols * K) & 1) != 0
            next_packed = tl.load(
                q_ptr + ((cols[:, None] * K + k0) // 2 + half[None, :] + 1) * q_stride,
                mask=nmask[:, None] & odd_row[:, None] & ((k0 + 2 * half + 1)[None, :] < K),
                other=0,
            )
            first = tl.where(odd_row[:, None], lo, hi)
            second = tl.where(odd_row[:, None], (next_packed >> 4).to(tl.int32), lo)
            codes = tl.interleave(first, second)
        else:
            codes = tl.interleave(hi, lo)
        valid = nmask[:, None] & kvalid[None, :]
        if AM_BLOCKS > 0:
            # BK is a multiple of BS, so one scale covers each BS-element
            # run. Load the run once and broadcast it instead of re-loading
            # the same scale for every element of the tile.
            block_offset = tl.arange(0, AM_BLOCKS)[None, :]
            blocks = (cols[:, None] * K + k0) // BS + block_offset
            block_valid = nmask[:, None] & ((k0 + block_offset * BS) < K)
            if COMPRESSED:
                code_index = tl.load(
                    am_ptr + blocks * absmax_stride, mask=block_valid, other=0,
                ).to(tl.int32)
                nested_code = tl.load(
                    nested_code_ptr + code_index * nested_code_stride, mask=block_valid, other=0.0,
                )
                nested_scale = tl.load(
                    nested_scale_ptr + (blocks // NESTED_BS) * nested_scale_stride,
                    mask=block_valid, other=0.0,
                )
                am_block = tl.where(block_valid, nested_code * nested_scale + offset, 0.0)
            else:
                am_block = tl.load(
                    am_ptr + blocks * absmax_stride, mask=block_valid, other=0.0,
                ).to(tl.float32)
            am = tl.reshape(
                tl.broadcast_to(am_block[:, :, None], (BN, AM_BLOCKS, BS)), (BN, BK),
            )
        else:
            blocks = (cols[:, None] * K + ks[None, :]) // BS
            if COMPRESSED:
                code_index = tl.load(
                    am_ptr + blocks * absmax_stride, mask=valid, other=0,
                ).to(tl.int32)
                nested_code = tl.load(
                    nested_code_ptr + code_index * nested_code_stride, mask=valid, other=0.0,
                )
                nested_scale = tl.load(
                    nested_scale_ptr + (blocks // NESTED_BS) * nested_scale_stride,
                    mask=valid, other=0.0,
                )
                am = tl.where(valid, nested_code * nested_scale + offset, 0.0)
            else:
                am = tl.load(
                    am_ptr + blocks * absmax_stride, mask=valid, other=0.0,
                ).to(tl.float32)
        cw = tl.load(code_ptr + codes * code_stride, mask=valid, other=0.0).to(tl.float32)
        w = (cw * am).to(acc_dtype)
        xv = tl.load(
            x_ptr + rows64[:, None] * stride_xm + ks[None, :] * stride_xk,
            mask=mmask[:, None] & kvalid[None, :], other=0.0,
        )
        acc = tl.dot(xv, tl.trans(w), acc)

    if HAS_BIAS:
        acc += tl.load(
            bias_ptr + cols * bias_stride, mask=nmask, other=0.0,
        )[None, :].to(tl.float32)
    tl.store(
        out_ptr + rows64[:, None] * N + cols[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mmask[:, None] & nmask[None, :],
    )


def matmul_4bit(
    x: torch.Tensor,
    qweight: torch.Tensor,
    quant_state,
    bias: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Fused ``x @ dequantize_4bit(qweight)`` reading the packed weights once."""

    out_features, in_features = quant_state.shape
    out_dtype = out_dtype or x.dtype
    x2, stride_xm, stride_xk = _activation_view(x, in_features)
    out = torch.empty((x2.shape[0], out_features), device=x.device, dtype=out_dtype)
    cfg = gemm_launch(x.device)
    grid = (triton.cdiv(x2.shape[0], cfg.block_m), triton.cdiv(out_features, cfg.block_n))
    packed_weight, q_stride = _flat_operand(qweight)
    codebook, code_stride = _codebook_view(quant_state, x.device)
    if bias is not None:
        bias_arg, bias_stride = _flat_operand(bias)
    else:
        bias_arg, bias_stride = x, 1

    absmax = quant_state.absmax
    compressed = absmax.dtype == torch.uint8
    nested_code = nested_scale = offset = x
    nested_code_stride = nested_scale_stride = 1
    nested_bs = 1
    if compressed:
        code, nested, offset, nested_bs = _compressed_scale_metadata(quant_state)
        if (
            absmax.numel() > 0
            and code.numel() >= 256
            and code.dtype == torch.float32
            and nested.dtype == torch.float32
            and code.device == absmax.device == nested.device
            and isinstance(offset, torch.Tensor)
            and offset.ndim == 0
            and offset.dtype == torch.float32
            and offset.device == absmax.device
        ):
            absmax_arg, absmax_stride = _flat_operand(absmax)
            nested_code, nested_code_stride = _flat_operand(code)
            nested_scale, nested_scale_stride = _flat_operand(nested)
            offset = offset.resolve_neg()
        else:
            # Preserve the portable fallback for non-standard compressed state.
            absmax_arg = _absmax_fp32(quant_state)
            absmax_stride = 1
            compressed = False
    else:
        absmax_arg, absmax_stride = _flat_operand(absmax)

    blocksize = int(quant_state.blocksize)
    am_blocks = (
        cfg.block_k // blocksize
        if blocksize > 0
        and cfg.block_k % blocksize == 0
        and in_features % blocksize == 0
        else 0
    )
    if am_blocks and (am_blocks & (am_blocks - 1)):
        # tl.arange requires a power-of-two extent; otherwise load per element.
        am_blocks = 0
    launch_kwargs = {"num_warps": cfg.num_warps, "num_stages": cfg.num_stages}
    if compressed:
        # Match the portable expansion's separate multiply and offset add.
        launch_kwargs["enable_fp_fusion"] = False
    _bnb_4bit_gemm_kernel[grid](
        x2, packed_weight, absmax_arg, codebook, bias_arg, out, x2.shape[0],
        nested_code, nested_scale, offset,
        stride_xm, stride_xk, q_stride, code_stride, bias_stride, absmax_stride,
        nested_code_stride, nested_scale_stride,
        in_features, out_features, blocksize,
        cfg.block_m, cfg.block_n, cfg.block_k,
        bias is not None, compressed, nested_bs, am_blocks,
        **launch_kwargs,
    )
    return out.reshape(x.shape[:-1] + (out_features,))


__all__ = [
    "BnbGemmLaunch",
    "available_for",
    "dequantize_4bit",
    "gemm_launch",
    "matmul_4bit",
    "should_use",
    "tuned_families",
]
