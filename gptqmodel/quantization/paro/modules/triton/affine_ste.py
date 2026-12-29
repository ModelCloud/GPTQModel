# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Fused Triton kernels for the Paro affine quantize/dequantize STE path.

The calibration loop evaluates the asymmetric pseudo-quantizer thousands of
times per stage. The composed reference graph and the fused autograd node both
spend ten kernel launches per call on a per-group elementwise transform: four
on the per-group quantizer parameters (``clamp``, ``neg``, ``round``,
``clamp``) and six passes over the full weight (``div``, ``round``, ``add``,
``clamp``, ``sub``, ``mul``), each of which re-reads and re-writes the whole
tensor. On MI350X/gfx950 the stage is launch-bound, so those passes cost far
more in queue latency and memory traffic than in arithmetic.

The kernels here evaluate the same arithmetic in a single pass. Every floating
point step keeps the reference semantics: ``div_rn`` for the exact
round-to-nearest division the eager graph performs, ``rint`` for the
round-half-to-even step behind ``torch.round``, and the clamp order the
reference uses, so the result is bitwise identical to the composed graph.

The forward writes the dequantized weight and two small per-group buffers
(``bounded_scale`` and ``round_zero_point``). Earlier versions also saved
``centered`` and ``-scaled / bounded_scale`` as two full-size tensors for the
backward; the backward now recomputes them from the saved input weight and the
small per-group buffers. That removes two full-size live intermediates from
every training step, and the backward's elementwise partials are either
produced in bounded row chunks by the torch hybrid path or by one reused
full-size Triton partial buffer.

Both backward variants keep the two per-group reductions in torch. Torch's
reduction order is what makes ``grad_scale`` bitwise reproducible, and a Triton
block reduction would sum the same terms in a different order; the elementwise
partials are therefore produced by the backward and reduced by the caller.
"""

from __future__ import annotations

from typing import Optional

import torch

from gptqmodel.utils.kernel import get_kernel_config


try:  # pragma: no cover - exercised implicitly by the availability probe
    import triton
    import triton.language as tl

    from gptqmodel.utils.triton_jit import jit as triton_jit

    if torch.version.hip is not None:
        from triton.language.extra.hip import libdevice as _libdevice
    else:
        from triton.language.extra.cuda import libdevice as _libdevice

    _AFFINE_STE_TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - Triton is an optional accelerator
    _AFFINE_STE_TRITON_AVAILABLE = False


_AFFINE_STE_BLOCK = 1024
# The torch hybrid backward processes this many elements (2 Mi elements, 8 MiB
# in FP32) per chunk. Larger values keep the elementwise kernels saturated but
# let the transient working set grow toward a full-weight copy; smaller values
# add launch overhead. 2 Mi elements cuts the 4096x4096 peak by more than half
# while remaining faster than the unchunked full-size backward on RTX 4090.
_AFFINE_STE_BACKWARD_CHUNK_ELEMS = 2 * 1024 * 1024


if _AFFINE_STE_TRITON_AVAILABLE:

    @triton_jit
    def _affine_qdq_forward_kernel(
        weight_ptr,
        scale_ptr,
        zero_point_ptr,
        bounded_scale_ptr,
        round_zero_point_ptr,
        out_ptr,
        num_elements,
        group_size,
        qmin,
        qmax,
        STORE_PARAMS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offsets = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offsets < num_elements
        group = offsets // group_size
        bounded_scale = tl.load(scale_ptr + group, mask=mask, other=1.0)
        bounded_scale = tl.minimum(tl.maximum(bounded_scale, 1e-5), 1e5)
        zero_point = tl.load(zero_point_ptr + group, mask=mask, other=0.0)
        round_zero_point = tl.minimum(tl.maximum(_libdevice.rint(-zero_point), qmin), qmax)
        weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0)
        scaled = tl.math.div_rn(weight, bounded_scale)
        quant = tl.minimum(tl.maximum(_libdevice.rint(scaled) + round_zero_point, qmin), qmax)
        centered = quant - round_zero_point
        if STORE_PARAMS:
            # Every element of a group clamps to the same value, so the group's
            # first element is the single writer that publishes it.
            first = mask & (offsets % group_size == 0)
            tl.store(bounded_scale_ptr + group, bounded_scale, mask=first)
            tl.store(round_zero_point_ptr + group, round_zero_point, mask=first)
        tl.store(out_ptr + offsets, centered * bounded_scale, mask=mask)


    @triton_jit
    def _affine_qdq_backward_mul_kernel(
        weight_ptr,
        grad_ptr,
        bounded_scale_ptr,
        round_zero_point_ptr,
        grad_weight_ptr,
        grad_scale_mul_ptr,
        num_elements,
        group_size,
        qmin,
        qmax,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offsets = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offsets < num_elements
        group = offsets // group_size
        bounded_scale = tl.load(bounded_scale_ptr + group, mask=mask, other=1.0)
        round_zero_point = tl.load(round_zero_point_ptr + group, mask=mask, other=0.0)
        weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0)
        grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0)
        scaled = tl.math.div_rn(weight, bounded_scale)
        quant = tl.minimum(tl.maximum(_libdevice.rint(scaled) + round_zero_point, qmin), qmax)
        centered = quant - round_zero_point
        grad_scaled = grad * bounded_scale
        tl.store(grad_weight_ptr + offsets, tl.math.div_rn(grad_scaled, bounded_scale), mask=mask)
        tl.store(grad_scale_mul_ptr + offsets, grad * centered, mask=mask)


    @triton_jit
    def _affine_qdq_backward_div_kernel(
        weight_ptr,
        grad_ptr,
        bounded_scale_ptr,
        grad_scale_div_ptr,
        num_elements,
        group_size,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offsets = pid * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        mask = offsets < num_elements
        group = offsets // group_size
        bounded_scale = tl.load(bounded_scale_ptr + group, mask=mask, other=1.0)
        weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0)
        grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0)
        scaled = tl.math.div_rn(weight, bounded_scale)
        neg_scaled_over_scale = tl.math.div_rn(-scaled, bounded_scale)
        grad_scaled = grad * bounded_scale
        tl.store(grad_scale_div_ptr + offsets, grad_scaled * neg_scaled_over_scale, mask=mask)


    def _affine_contiguous_view(weight: torch.Tensor, group_size: int) -> torch.Tensor:
        """Return the 2-D row view the kernels read without a redundant copy."""
        view = weight.reshape(-1, group_size)
        return view if view.is_contiguous() else view.contiguous()


    def _triton_qdq_forward(
        ctx,
        weight: torch.Tensor,
        scale: torch.Tensor,
        zero_point_float: torch.Tensor,
        qmin: int,
        qmax: int,
        group_size: int,
    ) -> torch.Tensor:
        """Run the fused forward kernel and keep only the input weight for backward."""
        view = _affine_contiguous_view(weight, group_size)
        num_elements = view.numel()
        out = torch.empty_like(view)
        bounded_scale = torch.empty_like(scale)
        round_zero_point = torch.empty_like(zero_point_float)
        grid = (triton.cdiv(num_elements, _AFFINE_STE_BLOCK),)
        _affine_qdq_forward_kernel[grid](
            view,
            scale,
            zero_point_float,
            bounded_scale,
            round_zero_point,
            out,
            num_elements,
            group_size,
            float(qmin),
            float(qmax),
            STORE_PARAMS=True,
            BLOCK=_AFFINE_STE_BLOCK,
        )
        ctx.save_for_backward(view, bounded_scale, round_zero_point)
        ctx.group_size = group_size
        ctx.qmin = qmin
        ctx.qmax = qmax
        ctx.zero_point_shape = zero_point_float.shape
        return out.reshape_as(weight)


    def _triton_qdq_forward_only(
        weight: torch.Tensor,
        scale: torch.Tensor,
        zero_point_float: torch.Tensor,
        qmin: int,
        qmax: int,
        group_size: int,
    ) -> torch.Tensor:
        """Run the fused forward kernel for callers outside the autograd graph."""
        view = _affine_contiguous_view(weight, group_size)
        num_elements = view.numel()
        out = torch.empty_like(view)
        grid = (triton.cdiv(num_elements, _AFFINE_STE_BLOCK),)
        _affine_qdq_forward_kernel[grid](
            view,
            scale,
            zero_point_float,
            out,
            out,
            out,
            num_elements,
            group_size,
            float(qmin),
            float(qmax),
            STORE_PARAMS=False,
            BLOCK=_AFFINE_STE_BLOCK,
        )
        return out.reshape_as(weight)


    def _affine_chunked_torch_backward(
        weight_view: torch.Tensor,
        bounded_scale: torch.Tensor,
        round_zero_point: torch.Tensor,
        grad_view: torch.Tensor,
        qmin: int,
        qmax: int,
        group_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Recompute the affine STE partials in bounded row chunks.

        The two per-row reductions stay in torch so ``grad_scale`` keeps the
        reference reduction order bitwise. Only the elementwise work is chunked,
        which bounds the transient working set independently of the layer size.
        """
        num_groups = weight_view.shape[0]
        grad_weight = torch.empty_like(weight_view)
        grad_scale = torch.empty(
            (num_groups, 1),
            dtype=weight_view.dtype,
            device=weight_view.device,
        )
        step = max(1, _AFFINE_STE_BACKWARD_CHUNK_ELEMS // group_size)
        for start in range(0, num_groups, step):
            end = min(start + step, num_groups)
            weight_chunk = weight_view[start:end]
            grad_chunk = grad_view[start:end]
            bounded = bounded_scale[start:end]
            round_zp = round_zero_point[start:end]
            scaled = weight_chunk / bounded
            neg_scaled_over_scale = -scaled / bounded
            scaled.round_()
            scaled.add_(round_zp)
            scaled.clamp_(qmin, qmax)
            scaled.sub_(round_zp)
            centered = scaled
            grad_scale_mul = (grad_chunk * centered).sum(dim=1, keepdim=True)
            del centered, scaled
            grad_scaled = grad_chunk * bounded
            torch.div(grad_scaled, bounded, out=grad_weight[start:end])
            grad_scale_div = (grad_scaled * neg_scaled_over_scale).sum(dim=1, keepdim=True)
            grad_scale[start:end] = grad_scale_mul + grad_scale_div
        return grad_weight, grad_scale


    class _AffineQuantDequantTritonSTE(torch.autograd.Function):
        """Fused Triton affine quantize/dequantize with a recomputing Triton backward.

        The forward writes only the dequantized weight and two small per-group
        buffers. The backward recomputes the centered and neg-scaled factors from
        the saved input weight, writes ``grad_weight`` and one reused partial
        buffer, and leaves the two per-group reductions to torch so
        ``grad_scale`` stays bitwise identical to the composed reference.
        """

        @staticmethod
        def forward(
            ctx,
            weight: torch.Tensor,
            scale: torch.Tensor,
            zero_point_float: torch.Tensor,
            qmin: int,
            qmax: int,
            group_size: int,
        ) -> torch.Tensor:
            return _triton_qdq_forward(ctx, weight, scale, zero_point_float, qmin, qmax, group_size)

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            weight_view, bounded_scale, round_zero_points = ctx.saved_tensors
            group_size = ctx.group_size
            grad_view = grad_output.reshape(-1, group_size).contiguous()
            num_elements = grad_view.numel()
            grad_weight = torch.empty_like(weight_view)
            partial = torch.empty_like(weight_view)
            grid = (triton.cdiv(num_elements, _AFFINE_STE_BLOCK),)
            _affine_qdq_backward_mul_kernel[grid](
                weight_view,
                grad_view,
                bounded_scale,
                round_zero_points,
                grad_weight,
                partial,
                num_elements,
                group_size,
                float(ctx.qmin),
                float(ctx.qmax),
                BLOCK=_AFFINE_STE_BLOCK,
            )
            grad_scale = partial.sum(dim=1, keepdim=True)
            _affine_qdq_backward_div_kernel[grid](
                weight_view,
                grad_view,
                bounded_scale,
                partial,
                num_elements,
                group_size,
                BLOCK=_AFFINE_STE_BLOCK,
            )
            grad_scale = grad_scale + partial.sum(dim=1, keepdim=True)
            grad_zero_point = grad_scale.new_zeros(ctx.zero_point_shape)
            return grad_weight.reshape_as(grad_output), grad_scale, grad_zero_point, None, None, None


    class _AffineQuantDequantHybridSTE(torch.autograd.Function):
        """Fused Triton forward with a chunked torch elementwise backward.

        The forward collapses the whole-tensor passes into one kernel and keeps
        only the input weight plus two small per-group buffers. The backward
        recomputes the elementwise factors in bounded row chunks so no full-size
        saved intermediate or partial tensor is ever materialized, while the
        per-row reductions remain torch's own.
        """

        @staticmethod
        def forward(
            ctx,
            weight: torch.Tensor,
            scale: torch.Tensor,
            zero_point_float: torch.Tensor,
            qmin: int,
            qmax: int,
            group_size: int,
        ) -> torch.Tensor:
            return _triton_qdq_forward(ctx, weight, scale, zero_point_float, qmin, qmax, group_size)

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            weight_view, bounded_scale, round_zero_points = ctx.saved_tensors
            group_size = ctx.group_size
            grad_view = grad_output.reshape(-1, group_size)
            grad_weight, grad_scale = _affine_chunked_torch_backward(
                weight_view,
                bounded_scale,
                round_zero_points,
                grad_view,
                ctx.qmin,
                ctx.qmax,
                group_size,
            )
            grad_zero_point = grad_scale.new_zeros(ctx.zero_point_shape)
            return grad_weight.reshape_as(grad_output), grad_scale, grad_zero_point, None, None, None


def affine_quant_dequant_ste_available() -> bool:
    """Report whether the fused Triton affine STE kernels can run on this host."""
    return _AFFINE_STE_TRITON_AVAILABLE and get_kernel_config().paro_affine_ste_triton


def affine_quant_dequant_ste_forward(
    weight: torch.Tensor,
    scale: torch.Tensor,
    zero_point_float: torch.Tensor,
    *,
    qmin: int,
    qmax: int,
    group_size: int,
) -> Optional[torch.Tensor]:
    """Run the fused Triton affine forward for value-only callers, or return None.

    This is the same arithmetic as ``affine_quant_dequant_ste`` without the
    autograd node and its saved input weight, for callers that are already
    outside the autograd graph.
    """
    if not affine_quant_dequant_ste_available():
        return None
    return _triton_qdq_forward_only(weight, scale, zero_point_float, qmin, qmax, group_size)


def affine_quant_dequant_ste(
    weight: torch.Tensor,
    scale: torch.Tensor,
    zero_point_float: torch.Tensor,
    *,
    qmin: int,
    qmax: int,
    group_size: int,
) -> Optional[torch.Tensor]:
    """Run the fused Triton affine STE path, or return None when it cannot apply."""
    if not affine_quant_dequant_ste_available():
        return None
    node = (
        _AffineQuantDequantTritonSTE
        if get_kernel_config().paro_affine_ste_triton_backward
        else _AffineQuantDequantHybridSTE
    )
    return node.apply(weight, scale, zero_point_float, qmin, qmax, group_size)
