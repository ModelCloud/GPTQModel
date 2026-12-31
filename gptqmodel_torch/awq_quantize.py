# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Weight-only affine RTN on the AWQ GEMM checkpoint grid."""

from typing import Optional

import torch

from .awq import _awq_round_quotient, pack_awq
from .scale_storage import scale_storage_floor


def _awq_affine_qparams(
    w: torch.Tensor,
    bits: int,
    *,
    scaled_zero_offset: bool = False,
    minimum: Optional[torch.Tensor] = None,
    maximum: Optional[torch.Tensor] = None,
    range_is_safe: bool = False,
    storage_dtype: Optional[torch.dtype] = None,
):
    """Choose affine metadata whose used codes can be decoded in the input dtype.

    ``storage_dtype`` is the dtype the checkpoint stores the scale in. The
    fitted scale is floored at its smallest positive subnormal, so a tiny but
    nonzero group stays representable instead of being lifted to a fixed
    absolute floor. It defaults to the input weight dtype.
    """

    if storage_dtype is None:
        storage_dtype = w.dtype
    scale_floor = scale_storage_floor(storage_dtype)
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
    scales = span.div_(span.new_tensor(max_code)).clamp_(min=scale_floor).to(device=w.device, dtype=w.dtype)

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
            wide_scales = wide_span.div_(wide_span.new_tensor(max_code)).clamp_(min=scale_floor)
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


_AWQ_CODE_TILE_ELEMENTS = 1 << 22
_AWQ_AFFINE_TILE_ELEMENTS = 1 << 20


def _awq_code_tile(tensor: torch.Tensor, rows: slice, leading: int) -> torch.Tensor:
    if tensor.ndim > 0 and tensor.shape[0] == leading:
        return tensor[rows]
    return tensor


def _awq_bound_affine_into(
    out: torch.Tensor,
    zeros: torch.Tensor,
    scales: torch.Tensor,
    max_code: int,
) -> torch.Tensor:
    # Code distances are exact integers in every supported checkpoint dtype.
    # Check the rounded decode, including finite values just outside ±finfo.max.
    decoded = (out - zeros).mul_(scales)
    if out.dtype != torch.uint8:
        decoded = decoded.to(out.dtype)
    out.add_(decoded == -float("inf"))
    out.add_(decoded == float("inf"), alpha=-1)
    return out.clamp_(0, max_code)


def _awq_bound_affine_tile(
    codes: torch.Tensor, zeros: torch.Tensor, scales: torch.Tensor, max_code: int
) -> torch.Tensor:
    return _awq_bound_affine_into(codes.clone(), zeros, scales, max_code)


def _awq_bound_affine_codes(
    codes: torch.Tensor, zeros: torch.Tensor, scales: torch.Tensor, max_code: int
) -> torch.Tensor:
    """Move an overflowing endpoint code one step into the finite range."""

    if codes.numel() <= _AWQ_CODE_TILE_ELEMENTS:
        return _awq_bound_affine_tile(codes, zeros, scales, max_code)
    leading = codes.shape[0]
    row_elements = codes.numel() // max(leading, 1)
    tile_rows = max(1, _AWQ_CODE_TILE_ELEMENTS // max(row_elements, 1))
    if leading <= tile_rows:
        return _awq_bound_affine_tile(codes, zeros, scales, max_code)
    result = codes.clone()
    for start in range(0, leading, tile_rows):
        rows = slice(start, min(start + tile_rows, leading))
        _awq_bound_affine_into(
            result[rows],
            _awq_code_tile(zeros, rows, leading),
            _awq_code_tile(scales, rows, leading),
            max_code,
        )
    return result


def _awq_bound_affine_codes_inplace(
    codes: torch.Tensor, zeros: torch.Tensor, scales: torch.Tensor, max_code: int
) -> torch.Tensor:
    """``_awq_bound_affine_codes`` for a freshly owned ``codes`` tensor."""

    if codes.numel() <= _AWQ_CODE_TILE_ELEMENTS:
        return _awq_bound_affine_into(codes, zeros, scales, max_code)
    leading = codes.shape[0]
    row_elements = codes.numel() // max(leading, 1)
    tile_rows = max(1, _AWQ_CODE_TILE_ELEMENTS // max(row_elements, 1))
    if leading <= tile_rows:
        return _awq_bound_affine_into(codes, zeros, scales, max_code)
    for start in range(0, leading, tile_rows):
        rows = slice(start, min(start + tile_rows, leading))
        _awq_bound_affine_into(
            codes[rows],
            _awq_code_tile(zeros, rows, leading),
            _awq_code_tile(scales, rows, leading),
            max_code,
        )
    return codes


def _awq_round_affine_codes(weight, scales, zeros, max_code, *, result_dtype=None):
    """Round the stored-grid quotient without a low-precision intermediate."""

    result_dtype = weight.dtype if result_dtype is None else result_dtype
    if weight.ndim == 0:
        return _awq_round_quotient(weight, scales).add_(zeros).clamp_(0, max_code).to(result_dtype)

    dtype = torch.promote_types(torch.promote_types(weight.dtype, scales.dtype), torch.float32)
    wide = dtype == torch.float32 and torch.float32 in (weight.dtype, scales.dtype)
    direct = weight.dtype == torch.float32 and wide
    # A float64 source already produces a full-width result of its own dtype;
    # tiling it would only add a second copy. FP64 rounding needs the smaller
    # tile budget, while FP32 rounding over half-precision operands can use
    # the larger tile to keep launch overhead low.
    if weight.dtype == torch.float64:
        return _awq_round_quotient(weight, scales).add_(zeros).clamp_(0, max_code).to(result_dtype)
    tile_elements = _AWQ_AFFINE_TILE_ELEMENTS if wide else _AWQ_CODE_TILE_ELEMENTS
    if weight.numel() <= tile_elements:
        return _awq_round_quotient(weight, scales).add_(zeros).clamp_(0, max_code).to(result_dtype)

    leading = weight.shape[0]
    row_elements = weight.numel() // max(leading, 1)
    tile_rows = max(1, tile_elements // max(row_elements, 1))
    if leading <= tile_rows:
        return _awq_round_quotient(weight, scales).add_(zeros).clamp_(0, max_code).to(result_dtype)
    result = torch.empty_like(weight, dtype=result_dtype)
    device = weight.device
    wide_device = device if device.type in ("cpu", "cuda") else "cpu"
    for start in range(0, leading, tile_rows):
        rows = slice(start, min(start + tile_rows, leading))
        tile_scale = _awq_code_tile(scales, rows, leading)
        tile_zero = _awq_code_tile(zeros, rows, leading)
        if direct:
            # Write the FP64-rounded quotient straight into the FP32 result
            # slice instead of materializing a second tile-sized FP32 plane.
            quotient = weight[rows].to(device=wide_device, dtype=torch.float64)
            quotient.div_(tile_scale.to(wide_device)).round_()
            if result_dtype == torch.float32:
                target = result[rows]
                target.copy_(quotient)
                target.add_(tile_zero).clamp_(0, max_code)
                del quotient, target
            else:
                tile = quotient.to(dtype=torch.float32)
                tile.add_(tile_zero).clamp_(0, max_code)
                result[rows].copy_(tile)
                del quotient, tile
        else:
            tile = _awq_round_quotient(weight[rows], tile_scale)
            tile.add_(tile_zero).clamp_(0, max_code)
            result[rows].copy_(tile)
            del tile
    return result


def _quantize_affine_groups(
    weight,
    bits,
    *,
    scaled_zero_offset=False,
    minimum=None,
    maximum=None,
    storage_dtype=None,
    codes_dtype=None,
):
    max_code = (1 << bits) - 1
    scales, zeros, repair = _awq_affine_qparams(
        weight,
        bits,
        scaled_zero_offset=scaled_zero_offset,
        minimum=minimum,
        maximum=maximum,
        storage_dtype=storage_dtype,
    )
    codes = _awq_round_affine_codes(weight, scales, zeros, max_code, result_dtype=codes_dtype)
    if repair:
        # Affine grids are monotone. When both ends fit, every used code
        # in that group fits. Keep the contiguous path for dense repairs.
        distance = torch.maximum(zeros, max_code - zeros)
        rows = (distance * scales).isinf().squeeze(1).nonzero(as_tuple=True)[0]
        del distance
        if rows.numel() > codes.shape[0] // 2:
            del rows
            codes = _awq_bound_affine_codes_inplace(codes, zeros, scales, max_code)
        elif rows.numel():
            repaired = _awq_bound_affine_codes(
                codes.index_select(0, rows),
                zeros.index_select(0, rows),
                scales.index_select(0, rows),
                max_code,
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
    # Codes are integers in [0, 255]; keep the full code plane in the
    # smallest unsigned dtype instead of the weight dtype. The packers cast
    # each packed field or lane to INT32 after reading it.
    codes, scales, zeros = _quantize_affine_groups(
        groups, bits, minimum=minimum, maximum=maximum, codes_dtype=torch.uint8
    )
    code_min, code_max = codes.aminmax(dim=1, keepdim=True)
    # The stored grid is monotone, so finite endpoint decodes bound every
    # used code in a group without reconstructing the full weight.
    finite = minimum.isfinite() & maximum.isfinite()
    finite &= ((code_min - zeros) * scales).isfinite() & ((code_max - zeros) * scales).isfinite()
    if not finite.all():
        raise ValueError("Weights and their decoded grid values must be finite")
    del minimum, maximum, code_min, code_max, finite

    qweight, qzeros = pack_awq(codes.reshape_as(weight).T, zeros.reshape(out_features, -1).T.to(torch.int32), bits)
    return {
        "qweight": qweight.contiguous(),
        "qzeros": qzeros.contiguous(),
        "scales": scales.reshape(out_features, -1).T.contiguous(),
    }
