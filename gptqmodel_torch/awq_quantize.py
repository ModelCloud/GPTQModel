# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Weight-only affine RTN on the AWQ GEMM checkpoint grid."""

from typing import Optional

import torch

from .awq import pack_awq


def _awq_round_quotient(numerator: torch.Tensor, divisor: torch.Tensor) -> torch.Tensor:
    """Round codes before narrowing can create a false half-step."""
    dtype = torch.promote_types(torch.promote_types(numerator.dtype, divisor.dtype), torch.float32)
    if dtype != torch.float32 or torch.float32 not in (numerator.dtype, divisor.dtype):
        quotient = numerator.to(dtype=dtype, copy=True)
        return quotient.div_(divisor).round_()

    # FP32 operands can lie sufficiently close to a midpoint that even FP32
    # division lands on the tie. Keep the wider scratch bounded for full weights.
    device = numerator.device
    wide_device = device if device.type in ("cpu", "cuda") else "cpu"
    tile_elements = 1 << 20
    if numerator.numel() <= tile_elements:
        quotient = numerator.to(device=wide_device, dtype=torch.float64)
        return quotient.div_(divisor.to(wide_device)).round_().to(device=device, dtype=dtype)

    result = torch.empty_like(numerator, dtype=dtype)
    divisors = divisor.broadcast_to(numerator.shape)
    tile_rows = max(1, tile_elements // numerator[0].numel())
    for start in range(0, numerator.shape[0], tile_rows):
        rows = slice(start, start + tile_rows)
        quotient = numerator[rows].to(device=wide_device, dtype=torch.float64)
        result[rows].copy_(quotient.div_(divisors[rows].to(wide_device)).round_())
    return result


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
    # Fit the range and divide before rounding the scale to checkpoint precision.
    wide = torch.promote_types(torch.promote_types(minimum.dtype, maximum.dtype), torch.float32)
    range_device = w.device
    if w.dtype == torch.float32:
        wide = torch.float64
        if range_device.type not in ("cpu", "cuda"):
            range_device = torch.device("cpu")
    span = maximum.to(range_device).to(wide) - minimum.to(range_device).to(wide)
    # A tensor divisor uses division on CUDA. A rounded scalar reciprocal
    # can push an exact checkpoint midpoint to the adjacent scale.
    scales = span.clamp_(min=1e-5).div_(span.new_tensor(max_code)).to(device=w.device, dtype=w.dtype)

    # A finite input range can overflow its low-precision subtraction. The
    # maximum code can also decode outside the dtype even when the scale itself
    # is finite (for example 15 * 4368 > FP16_MAX).
    scale_limit = limits.max / max_code
    repair_mask = None
    if not range_is_safe:
        repair_mask = ~(scales * max_code).isfinite()
        if scaled_zero_offset:
            repair_mask |= scales.float() > scale_limit
    repair = repair_mask is not None and bool(repair_mask.any())
    if repair:
        if w.dtype == torch.bfloat16:
            # BF16 spans can overflow FP32. Fit them in FP64 to avoid rounding
            # the two endpoints separately before subtracting them.
            wide_device = w.device if w.device.type in ("cpu", "cuda") else "cpu"
            wide_span = maximum.to(wide_device).double() - minimum.to(wide_device).double()
            wide_scales = wide_span.clamp_(min=1e-5).div_(wide_span.new_tensor(max_code))
            scales = torch.where(scales.isinf(), wide_scales.to(w.dtype).to(w.device), scales)

        # Round the safe scale bound once in checkpoint precision. Its nearest
        # lower neighbor is sufficient when that rounding overflows the decode.
        one_sided = (minimum == 0) | (maximum == 0)
        safe_scale = scales.new_tensor(scale_limit)
        safe_scale = torch.where(
            (safe_scale * max_code).isinf(),
            torch.nextafter(safe_scale, scales.new_zeros(())),
            safe_scale,
        )
        scales = torch.where(one_sided & (scales * max_code).isinf(), safe_scale, scales)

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

    # Code distances are exact integers in every supported checkpoint dtype.
    # Check the rounded decode, including finite values just outside ±finfo.max.
    decoded = (codes - zeros).mul_(scales).to(codes.dtype)
    codes = torch.where(decoded == -float("inf"), codes + 1, codes)
    codes = torch.where(decoded == float("inf"), codes - 1, codes)
    return codes.clamp_(0, max_code)


def _awq_round_affine_codes(weight, scales, zeros, max_code):
    """Round the stored-grid quotient without a low-precision intermediate."""
    return _awq_round_quotient(weight, scales).add_(zeros).clamp_(0, max_code).to(weight.dtype)


def _quantize_affine_groups(weight, bits, *, scaled_zero_offset=False, minimum=None, maximum=None):
    max_code = (1 << bits) - 1
    scales, zeros, repair = _awq_affine_qparams(
        weight, bits, scaled_zero_offset=scaled_zero_offset, minimum=minimum, maximum=maximum,
    )
    codes = _awq_round_affine_codes(weight, scales, zeros, max_code)
    if repair:
        # Affine grids are monotone. When both ends fit, every used code
        # in that group fits. Keep the contiguous path for dense repairs.
        distance = torch.maximum(zeros, max_code - zeros)
        rows = (distance * scales).isinf().squeeze(1).nonzero(as_tuple=True)[0]
        del distance
        if rows.numel() > codes.shape[0] // 2:
            del rows
            codes = _awq_bound_affine_codes(codes, zeros, scales, max_code)
        elif rows.numel():
            repaired = _awq_bound_affine_codes(
                codes.index_select(0, rows), zeros.index_select(0, rows), scales.index_select(0, rows), max_code,
            )
            codes.index_copy_(0, rows, repaired)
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
    minimum, maximum = groups.aminmax(dim=1, keepdim=True)
    codes, scales, zeros = _quantize_affine_groups(groups, bits, minimum=minimum, maximum=maximum)
    code_min, code_max = codes.aminmax(dim=1, keepdim=True)
    # The stored grid is monotone, so finite endpoint decodes bound every
    # used code in a group without reconstructing the full weight.
    finite = minimum.isfinite() & maximum.isfinite()
    finite &= ((code_min - zeros) * scales).isfinite() & ((code_max - zeros) * scales).isfinite()
    if not finite.all():
        raise ValueError("Weights and their decoded grid values must be finite")
    del minimum, maximum, code_min, code_max, finite

    qweight, qzeros = pack_awq(
        codes.reshape_as(weight).T.to(torch.int32), zeros.reshape(out_features, -1).T.to(torch.int32), bits
    )
    return {
        "qweight": qweight.contiguous(),
        "qzeros": qzeros.contiguous(),
        "scales": scales.reshape(out_features, -1).T.contiguous(),
    }
