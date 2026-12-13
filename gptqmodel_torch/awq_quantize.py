# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Weight-only affine RTN on the AWQ GEMM checkpoint grid."""

from typing import Optional

import torch

from .awq import pack_awq


def _awq_round_quotient(numerator: torch.Tensor, divisor: torch.Tensor) -> torch.Tensor:
    """Round a quotient without first rounding it to a half-precision grid."""
    dtype = torch.promote_types(torch.promote_types(numerator.dtype, divisor.dtype), torch.float32)
    quotient = numerator.to(dtype=dtype, copy=True)
    return quotient.div_(divisor).round_()


def _awq_affine_qparams(
    w: torch.Tensor,
    bits: int,
    *,
    scaled_zero_offset: bool = False,
    minimum: Optional[torch.Tensor] = None,
    maximum: Optional[torch.Tensor] = None,
    range_is_safe: bool = False,
):
    """Choose affine metadata whose used codes can be decoded in the input dtype."""

    zero = torch.zeros_like(w[:, :1])
    if maximum is None:
        maximum = w.amax(dim=1, keepdim=True)
    if minimum is None:
        minimum = w.amin(dim=1, keepdim=True)
    maximum = torch.maximum(maximum, zero)
    minimum = torch.minimum(minimum, zero)
    max_code = (1 << bits) - 1
    limits = torch.finfo(w.dtype)
    # Strategy bounds are selected in a wide dtype so a finite FP16 range can
    # neither overflow `center + sigma * deviation` nor its subtraction. Narrow
    # only the resulting scale: even STDCLIP's widest FP16 interval (6 * std,
    # and std <= 65504) gives 393024 / 15 = 26202, which is representable. RTN
    # bounds arrive in `w.dtype` and keep the original expression exactly.
    wide = torch.promote_types(minimum.dtype, maximum.dtype)
    scales = (maximum.to(wide) - minimum.to(wide)).clamp(min=1e-5) / max_code
    if wide != w.dtype:
        scales = scales.to(w.dtype)

    # A finite input range can overflow its low-precision subtraction. The
    # maximum code can also decode outside the dtype even when the scale itself
    # is finite (for example 15 * 4368 > FP16_MAX).
    scale_limit = limits.max / max_code
    repair_mask = None if range_is_safe else ~torch.isfinite(scales) | (scales.float() > scale_limit)
    repair = repair_mask is not None and bool(repair_mask.any())
    if repair:
        wide_scales = (maximum.float() / max_code - minimum.float() / max_code).clamp(min=1e-5 / max_code)
        scales = torch.where(~torch.isfinite(scales), wide_scales.to(w.dtype), scales)

        # One-sided groups can keep their endpoint code by lowering the scale
        # one representable step below the largest safe scale.
        one_sided = (minimum == 0) | (maximum == 0)
        safe_scale = torch.tensor(scale_limit * (1 - limits.eps), dtype=w.dtype, device=w.device)
        scales = torch.where(
            one_sided & (scales.float() > scale_limit),
            safe_scale,
            scales,
        )

    zeros = _awq_round_quotient(minimum, scales).neg_().clamp_(0, max_code)
    if repair and scaled_zero_offset:
        # GEMV-fast stores -scale * zero in FP16. Both that offset and every
        # possible decoded code must fit, including after zero-point rounding.
        for _ in range(max_code + 1):
            distance = torch.maximum(zeros, max_code - zeros).float().clamp(min=1)
            safe_scale = ((limits.max / distance) * (1 - limits.eps)).to(w.dtype)
            scales = torch.where(scales < safe_scale, scales, safe_scale)
            zeros = _awq_round_quotient(minimum, scales).neg_().clamp_(0, max_code)
            distance = torch.maximum(zeros, max_code - zeros).float()
            offset_wide = -scales.float() * zeros.float()
            offset_exact = offset_wide.to(w.dtype).float() == offset_wide
            # A rounded offset biases zero-valued weights in the native half
            # FMA. For boundary groups, move down to the nearest scale whose
            # offset is exactly representable in the checkpoint dtype.
            needs_step = (scales.float() * distance > limits.max) | (repair_mask & ~offset_exact)
            if not bool(needs_step.any()):
                break
            scales = torch.where(
                needs_step,
                (scales.float() * (1 - limits.eps)).to(w.dtype),
                scales,
            )
        else:
            raise ValueError("AWQ scaled zero point cannot be represented")

    return scales.to(w.dtype), zeros.to(w.dtype), repair


def _awq_bound_affine_codes(
    codes: torch.Tensor, zeros: torch.Tensor, scales: torch.Tensor, max_code: int
) -> torch.Tensor:
    """Move an overflowing endpoint code one step into the finite range."""

    limit = torch.finfo(codes.dtype).max
    decoded = (codes.float() - zeros.float()) * scales.float()
    codes = torch.where(decoded < -limit, codes + 1, codes)
    codes = torch.where(decoded > limit, codes - 1, codes)
    return codes.clamp_(0, max_code)


def _awq_round_affine_codes(weight, scales, zeros, max_code):
    """Round the stored-grid quotient without a low-precision intermediate."""
    return _awq_round_quotient(weight, scales).add_(zeros).clamp_(0, max_code).to(weight.dtype)


def _quantize_affine_groups(weight, bits, *, scaled_zero_offset=False):
    max_code = (1 << bits) - 1
    scales, zeros, repair = _awq_affine_qparams(weight, bits, scaled_zero_offset=scaled_zero_offset)
    codes = _awq_round_affine_codes(weight, scales, zeros, max_code)
    if repair:
        codes = _awq_bound_affine_codes(codes, zeros, scales, max_code)
    return codes, scales, zeros


@torch.no_grad()
def quantize_awq_weight(weight: torch.Tensor, *, bits: int = 4, group_size: int = 128) -> dict[str, torch.Tensor]:
    """Pack a dense Linear weight [out, in] using asymmetric groupwise round-to-nearest.

    Returns contiguous qweight, qzeros and scales for the AWQ GEMM layout.
    Store bits and group_size alongside these tensors for dequantize_gemm.
    Set group_size=-1 to use one scale per output channel.
    """
    if weight.ndim != 2 or not weight.numel():
        raise ValueError("Expected a nonempty [out_features, in_features] weight")
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("Expected float16, bfloat16, or float32 weights")
    if type(bits) is not int or not 2 <= bits <= 8:
        raise ValueError("bits must be an integer between 2 and 8")
    out_features, in_features = weight.shape
    if bits == 4 and out_features % 8:
        raise ValueError("INT4 requires out_features divisible by 8")
    group = in_features if group_size == -1 else group_size
    if type(group_size) is not int or group <= 0 or in_features % group:
        raise ValueError("group_size must be -1 or a positive divisor of in_features")
    groups = weight.reshape(-1, group)
    codes, scales, zeros = _quantize_affine_groups(groups, bits)
    if not (torch.isfinite(groups) & torch.isfinite((codes - zeros) * scales)).all():
        raise ValueError("Weights and their decoded grid values must be finite")
    qweight, qzeros = pack_awq(
        codes.reshape_as(weight).T.to(torch.int32), zeros.reshape(out_features, -1).T.to(torch.int32), bits
    )
    return {
        "qweight": qweight.contiguous(),
        "qzeros": qzeros.contiguous(),
        "scales": scales.reshape(out_features, -1).T.contiguous(),
    }
