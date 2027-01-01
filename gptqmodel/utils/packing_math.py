# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from gptqmodel_torch.awq import awq_affine_codes


def scale_to_storage_dtype(
    scales: torch.Tensor, dtype: torch.dtype, *, label: str = "AWQ scales"
) -> torch.Tensor:
    """Cast scales to the dtype a kernel stores, rejecting lossy endpoints.

    A scale that overflows to infinity or underflows to zero is not
    representable in the storage dtype.  Every code derived from that scale is
    then wrong, and a later clamp cannot recover the lost information.  Check
    the actual cast result so the decision matches what the kernel will load.
    """
    converted = scales.to(dtype)
    if not bool(torch.isfinite(converted).all()):
        raise ValueError(
            f"{label} cannot be stored in {dtype}: the converted scale is not "
            "finite; use a wider scale dtype or a backend that keeps FP32 scales."
        )
    if bool(((scales != 0) & (converted == 0)).any()):
        raise ValueError(
            f"{label} cannot be stored in {dtype}: a nonzero scale underflows to "
            "zero; use a wider scale dtype or a backend that keeps FP32 scales."
        )
    return converted


def scaled_zero_offset(scales: torch.Tensor, zeros: torch.Tensor, *, validate: bool = True) -> torch.Tensor:
    """Build an affine offset for backends that store it in the scale dtype."""
    offset = (-scales.float() * zeros.float()).to(scales.dtype)
    if validate and not torch.isfinite(offset).all():
        raise ValueError(
            f"Scaled zero-point offset is not finite in {scales.dtype}; "
            "use a wider compute dtype or a backend that stores integer zero points."
        )
    return offset.contiguous()


def zero_points_in_scale_dtype(
    scales: torch.Tensor, zeros: torch.Tensor
) -> torch.Tensor:
    """Store logical zero points in the narrow scale dtype a kernel consumes.

    The asymmetric Machete mainloop subtracts the zero point from the upcast
    integer code *before* multiplying by the scale.  Zero points are small
    integers, so the subtraction is exact in FP16/BF16 and the scale multiply is
    the only rounding step: ``round((code - zero) * scale)``.  A zero point that
    would change when stored in the scale dtype must fail instead of silently
    perturbing the affine term.
    """
    converted = zeros.to(scales.dtype)
    if zeros.dtype == torch.int32:
        # Every INT32 is finite and exact in FP64. Compare in FP64 so a
        # nonfinite or rounded cast fails. CUDA promotes the source in the
        # comparison kernel without materializing a second FP64 table.
        valid = (converted.to(torch.float64) == zeros).all()
    else:
        exact = converted.to(torch.float64) == zeros.to(torch.float64)
        valid = torch.isfinite(converted).all() & exact.all()
    if not bool(valid):
        raise ValueError(
            f"Zero points cannot be stored exactly in {scales.dtype}; "
            "Machete subtracts them from the integer code before scaling."
        )
    return converted.contiguous()


def _validate_narrow_products(
    codes: torch.Tensor,
    zeros: torch.Tensor | int,
    scales: torch.Tensor,
    group_size: int,
    *,
    error_message: str,
) -> None:
    if group_size <= 0:
        raise ValueError(f"group_size must be positive, got {group_size}.")
    group_count = scales.shape[0] if isinstance(zeros, int) else zeros.shape[0]
    rows = min(codes.shape[0], group_count * group_size)
    if rows == 0:
        return

    full_groups, remainder = divmod(rows, group_size)
    finite = None
    if full_groups:
        # Codes and zero points are small integers: the difference is exact in
        # the narrow scale dtype, and the multiply below is the only rounding.
        grouped = codes[:full_groups * group_size].reshape(
            full_groups, group_size, *codes.shape[1:]
        )
        if isinstance(zeros, int):
            difference = grouped - zeros
        else:
            zero_blocks = zeros[:full_groups].reshape(
                full_groups,
                *([1] * (codes.ndim - zeros.ndim + 1)),
                *zeros.shape[1:],
            )
            difference = grouped - zero_blocks
        group_scales = scales[:full_groups].reshape(
            full_groups,
            *([1] * (codes.ndim - scales.ndim)),
            *scales.shape[1:],
        )
        max_difference = difference.abs_().amax(dim=1)
        products = max_difference.to(scales.dtype) * group_scales
        finite = torch.isfinite(products).all()
    if remainder:
        block = codes[full_groups * group_size:rows]
        if isinstance(zeros, int):
            difference = block - zeros
        else:
            difference = block - zeros[full_groups]
        max_difference = difference.abs().amax(dim=0)
        products = max_difference.to(scales.dtype) * scales[full_groups]
        remainder_finite = torch.isfinite(products).all()
        finite = remainder_finite if finite is None else finite & remainder_finite
    if not bool(finite):
        raise ValueError(error_message)


def validate_narrow_affine_products(
    codes: torch.Tensor,
    zeros: torch.Tensor,
    scales: torch.Tensor,
    group_size: int,
) -> None:
    """Reject ``(code - zero) * scale`` products that overflow the scale dtype.

    The asymmetric Machete mainloop dequantizes each weight as
    ``round((code - zero) * scale)`` in the scale dtype.  A product outside that
    dtype's finite range is not representable by the kernel, so fail before the
    packed runtime layout replaces the checkpoint tensors.  The per-group
    maximum is evaluated with the same narrow subtraction and multiply the
    kernel performs, so the boundary matches the operand that would overflow.
    """
    _validate_narrow_products(
        codes,
        zeros,
        scales,
        group_size,
        error_message=(
            f"Scaled zero-point product is not finite in {scales.dtype}; "
            "the dequantized weight cannot be represented by the kernel."
        ),
    )


def validate_narrow_symmetric_products(
    codes: torch.Tensor,
    bias: int,
    scales: torch.Tensor,
    group_size: int,
) -> None:
    """Reject ``(code - bias) * scale`` products that overflow the scale dtype.

    The symmetric Machete mainloop converts each biased unsigned code to its
    signed value in the scale dtype and then multiplies by the group scale.
    Evaluate the same narrow subtraction and multiply so a checkpoint whose
    decoded weight would become infinite is rejected before its packed layout
    is replaced.
    """
    _validate_narrow_products(
        codes,
        bias,
        scales,
        group_size,
        error_message=(
            f"Scaled symmetric weight product is not finite in {scales.dtype}; "
            "the dequantized weight cannot be represented by the kernel."
        ),
    )


def awq_storage_dtype(scale_dtype: torch.dtype, *, gemm: bool) -> torch.dtype:
    """Resolve the checkpoint scale dtype exactly as the AWQ packers store it.

    AWQ GEMM keeps an FP16 or BF16 source scale and otherwise stores FP16.
    AWQ GEMV and GEMV-fast always store FP16.
    """
    if gemm and scale_dtype in (torch.float16, torch.bfloat16):
        return scale_dtype
    return torch.float16


def awq_packed_codes(
    weight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    g_idx: torch.Tensor,
    *,
    bits: int,
    scale_dtype: torch.dtype,
) -> torch.Tensor:
    """Recover the codes the AWQ packers store for the target scale dtype."""
    return awq_affine_codes(weight, scales.to(scale_dtype), zeros, g_idx, (1 << bits) - 1)
