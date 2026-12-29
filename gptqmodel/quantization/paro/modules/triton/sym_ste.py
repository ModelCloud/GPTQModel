# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Fused Triton kernels for the Paro symmetric quantize/dequantize STE path.

Paro forces ``sym=True`` (``_require_paro_sym``) and the default
``fast`` quantizer implementation keeps that symmetry
(``_quantizer_sym_for_impl``), so the symmetric branch of
``pseudo_quantize_dequant`` is the branch every calibration optimizer step
evaluates. It is also the branch that never got a fused node: the composed
reference graph spends five launches on the forward (``clamp`` on the scale,
``div``, ``round``, ``clamp``, ``mul``) and ten more on the backward (the two
straight-through nodes are pass-throughs, but the multiply and the division
each contribute a value gradient plus a per-group scale reduction), and each of
those passes re-reads and re-writes the whole transformed weight. On MI350X the
stage is launch-bound -- the calibration loop runs tens of optimizer steps per
linear across every linear in the model -- so those passes cost far more in
queue latency and memory traffic than in arithmetic.

The kernel here evaluates the same arithmetic in a single pass. Every floating
point step keeps the reference semantics: ``div_rn`` for the exact
round-to-nearest division the eager graph performs, ``rint`` for the
round-half-to-even step behind ``torch.round``, and the clamp order the
reference uses, so the result is bitwise identical to the composed graph.

The forward writes the dequantized weight and a small per-group bounded-scale
buffer. Earlier versions also saved ``quant`` and ``-scaled / bounded_scale``
as two full-size intermediates for the backward; the backward now recomputes
them from the saved input weight and bounded scale in bounded row chunks. That
removes two full-size live intermediates from every optimizer step and bounds
the backward's transient working set.

The backward keeps the two per-group reductions in torch. Torch's reduction
order is what makes ``grad_scale`` bitwise reproducible, and a Triton block
reduction would sum the same terms in a different order; the elementwise
partials are therefore produced by the same torch spelling the reference uses
and reduced by the caller.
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

    _SYM_STE_TRITON_AVAILABLE = True
except Exception:  # pragma: no cover - Triton is an optional accelerator
    _SYM_STE_TRITON_AVAILABLE = False


_SYM_STE_BLOCK = 1024
# Process this many elements (2 Mi elements, 8 MiB in FP32) per backward chunk.
# See the affine STE module for the measured trade-off on RTX 4090.
_SYM_STE_BACKWARD_CHUNK_ELEMS = 2 * 1024 * 1024

if _SYM_STE_TRITON_AVAILABLE:

    @triton_jit
    def _sym_qdq_forward_kernel(
        weight_ptr,
        scale_ptr,
        bounded_scale_ptr,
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
        weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0)
        scaled = tl.math.div_rn(weight, bounded_scale)
        quant = tl.minimum(tl.maximum(_libdevice.rint(scaled), qmin), qmax)
        if STORE_PARAMS:
            # Every element of a group clamps to the same value, so the group's
            # first element is the single writer that publishes it.
            tl.store(
                bounded_scale_ptr + group,
                bounded_scale,
                mask=mask & (offsets % group_size == 0),
            )
        tl.store(out_ptr + offsets, quant * bounded_scale, mask=mask)


    def _sym_contiguous_view(weight: torch.Tensor, group_size: int) -> torch.Tensor:
        """Return the 2-D row view the kernel reads without a redundant copy."""
        view = weight.reshape(-1, group_size)
        return view if view.is_contiguous() else view.contiguous()


    def _triton_sym_qdq_forward(
        ctx,
        weight: torch.Tensor,
        scale: torch.Tensor,
        qmin: int,
        qmax: int,
        group_size: int,
    ) -> torch.Tensor:
        """Run the fused forward kernel and keep only the input weight for backward."""
        view = _sym_contiguous_view(weight, group_size)
        num_elements = view.numel()
        out = torch.empty_like(view)
        bounded_scale = torch.empty_like(scale)
        grid = (triton.cdiv(num_elements, _SYM_STE_BLOCK),)
        _sym_qdq_forward_kernel[grid](
            view,
            scale,
            bounded_scale,
            out,
            num_elements,
            group_size,
            float(qmin),
            float(qmax),
            STORE_PARAMS=True,
            BLOCK=_SYM_STE_BLOCK,
        )
        ctx.save_for_backward(view, bounded_scale)
        ctx.group_size = group_size
        ctx.qmin = qmin
        ctx.qmax = qmax
        return out.reshape_as(weight)


    def _triton_sym_qdq_forward_only(
        weight: torch.Tensor,
        scale: torch.Tensor,
        qmin: int,
        qmax: int,
        group_size: int,
    ) -> torch.Tensor:
        """Run the fused forward kernel for callers outside the autograd graph."""
        view = _sym_contiguous_view(weight, group_size)
        num_elements = view.numel()
        out = torch.empty_like(view)
        grid = (triton.cdiv(num_elements, _SYM_STE_BLOCK),)
        _sym_qdq_forward_kernel[grid](
            view,
            scale,
            out,
            out,
            num_elements,
            group_size,
            float(qmin),
            float(qmax),
            STORE_PARAMS=False,
            BLOCK=_SYM_STE_BLOCK,
        )
        return out.reshape_as(weight)


    def _sym_chunked_torch_backward(
        weight_view: torch.Tensor,
        bounded_scale: torch.Tensor,
        grad_view: torch.Tensor,
        qmin: int,
        qmax: int,
        group_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Recompute the symmetric STE partials in bounded row chunks.

        The per-row reductions stay in torch so ``grad_scale`` keeps the
        reference reduction order bitwise; only the elementwise work is chunked.
        """
        num_groups = weight_view.shape[0]
        grad_weight = torch.empty_like(weight_view)
        grad_scale = torch.empty(
            (num_groups, 1),
            dtype=weight_view.dtype,
            device=weight_view.device,
        )
        step = max(1, _SYM_STE_BACKWARD_CHUNK_ELEMS // group_size)
        for start in range(0, num_groups, step):
            end = min(start + step, num_groups)
            weight_chunk = weight_view[start:end]
            grad_chunk = grad_view[start:end]
            bounded = bounded_scale[start:end]
            scaled = weight_chunk / bounded
            neg_scaled_over_scale = -scaled / bounded
            scaled.round_()
            scaled.clamp_(qmin, qmax)
            quant = scaled
            grad_scale_mul = (grad_chunk * quant).sum(dim=1, keepdim=True)
            del quant, scaled
            grad_quant = grad_chunk * bounded
            torch.div(grad_quant, bounded, out=grad_weight[start:end])
            grad_scale_div = (grad_quant * neg_scaled_over_scale).sum(dim=1, keepdim=True)
            grad_scale[start:end] = grad_scale_mul + grad_scale_div
        return grad_weight, grad_scale


    class _SymQuantDequantTritonSTE(torch.autograd.Function):
        """Fused Triton symmetric quantize/dequantize with a chunked torch backward.

        The forward writes only the dequantized weight and a small per-group
        bounded-scale buffer. The backward recomputes the quantized codes and the
        neg-scaled factor from the saved input weight in bounded row chunks, then
        keeps the two per-group reductions in torch so ``grad_scale`` is bitwise
        identical to the composed reference.
        """

        @staticmethod
        def forward(
            ctx,
            weight: torch.Tensor,
            scale: torch.Tensor,
            qmin: int,
            qmax: int,
            group_size: int,
        ) -> torch.Tensor:
            return _triton_sym_qdq_forward(ctx, weight, scale, qmin, qmax, group_size)

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor):
            weight_view, bounded_scale = ctx.saved_tensors
            group_size = ctx.group_size
            grad_view = grad_output.reshape(-1, group_size)
            grad_weight, grad_scale = _sym_chunked_torch_backward(
                weight_view,
                bounded_scale,
                grad_view,
                ctx.qmin,
                ctx.qmax,
                group_size,
            )
            return grad_weight.reshape_as(grad_output), grad_scale, None, None, None


def sym_quant_dequant_ste_available() -> bool:
    """Report whether the fused Triton symmetric STE kernels can run on this host."""
    return _SYM_STE_TRITON_AVAILABLE and get_kernel_config().paro_sym_ste_triton


def sym_quant_dequant_ste_forward(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    qmin: int,
    qmax: int,
    group_size: int,
) -> Optional[torch.Tensor]:
    """Run the fused Triton symmetric forward for value-only callers, or return None.

    This is the same arithmetic as ``sym_quant_dequant_ste`` without the
    autograd node and its saved input weight, for callers that are already
    outside the autograd graph.
    """
    if not sym_quant_dequant_ste_available():
        return None
    return _triton_sym_qdq_forward_only(weight, scale, qmin, qmax, group_size)


def sym_quant_dequant_ste(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    qmin: int,
    qmax: int,
    group_size: int,
) -> Optional[torch.Tensor]:
    """Run the fused Triton symmetric STE path, or return None when it cannot apply."""
    if not sym_quant_dequant_ste_available():
        return None
    return _SymQuantDequantTritonSTE.apply(weight, scale, qmin, qmax, group_size)
