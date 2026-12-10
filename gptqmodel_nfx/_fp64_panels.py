# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded NFX projection and gradients from transient output-row panels."""

from contextlib import nullcontext

import torch


def _forward_panels(x, packed, escapes, base, bias, decode, rows, gemm, *, functional=False):
    m, k = x.shape
    out = None if functional else x.new_empty((m, packed.shape[0]))
    pieces = [] if functional else None
    x = x.resolve_neg().contiguous()
    for start in range(0, packed.shape[0], rows):
        stop = min(start + rows, packed.shape[0])
        # Packed integer buffers have no tangent. The decoder writes through
        # raw pointers, so it must allocate an ordinary tensor under torch.func.
        with torch._C._DisableFuncTorch() if functional else nullcontext():
            weight = decode(packed[start:stop], escapes, base, stop - start, k).view(x.dtype)
        panel_bias = None if bias is None else bias[start:stop]
        if functional:
            pieces.append(torch.nn.functional.linear(x, weight, panel_bias))
        else:
            panel = out[:, start:stop]
            if gemm is None:
                torch.mm(x, weight.T, out=panel)
                if panel_bias is not None:
                    panel.add_(panel_bias)
            else:
                gemm(x, weight, panel_bias, out=panel)
        # Release before allocating the next panel on the caller's stream.
        del weight
    return torch.cat(pieces, dim=1) if functional else out


class _DifferentiablePanels(torch.autograd.Function):
    """Save packed weights for the input gradient and reconstruct one panel at a time."""

    @staticmethod
    def forward(ctx, x, packed, escapes, base, bias, decode, rows):
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(packed, escapes)
            ctx.decode, ctx.base, ctx.rows, ctx.k, ctx.dtype = decode, base, rows, x.shape[1], x.dtype
        return _forward_panels(x, packed, escapes, base, bias, decode, rows, None)

    @staticmethod
    def backward(ctx, grad_out):
        grad_x = None
        if ctx.needs_input_grad[0]:
            packed, escapes = ctx.saved_tensors
            grad_x = grad_out.new_zeros((grad_out.shape[0], ctx.k))
            for start in range(0, packed.shape[0], ctx.rows):
                stop = min(start + ctx.rows, packed.shape[0])
                weight = ctx.decode(packed[start:stop], escapes, ctx.base, stop - start, ctx.k).view(ctx.dtype)
                grad_x.addmm_(grad_out[:, start:stop], weight)
                del weight
        grad_bias = grad_out.sum(0) if ctx.needs_input_grad[4] else None
        return grad_x, None, None, None, grad_bias, None, None


def packed_linear(x, packed, escapes, base, bias, decode, gemm=None, *, panel_rows=None):
    n = packed.shape[0]
    # At large M, keep the decoded panel near the bytes saved by the NF57
    # encoding. At small M, 1024 output rows give cuBLAS enough independent
    # blocks to fill Ada. All panel starts remain four-byte aligned.
    rows = panel_rows
    if rows is None and x.dtype == torch.float32:
        bytes_per_row = x.shape[1] * x.element_size()
        savings = n * bytes_per_row - packed.nbytes - escapes.nbytes
        # Keep one MiB of headroom for runtime overhead. Four output rows
        # preserve the packed decoder's alignment for any supported K.
        budget = max(4, (savings - (1 << 20)) // bytes_per_row)
        rows = min(1024, 1 << (budget.bit_length() - 1))
    elif rows is None:
        rows = 1024 if x.shape[0] < 512 else max(64, min(896, (n // 9 // 64) * 64))
    elif rows <= 0 or rows % 4:
        raise ValueError("panel_rows must be a positive multiple of four")
    # Transform rules for native linear support batched and forward-mode AD.
    # Direct writes to an output view cannot carry those tangents.
    if (torch._C._are_functorch_transforms_active()
            or torch.autograd.forward_ad.unpack_dual(x).tangent is not None
            or (bias is not None and torch.autograd.forward_ad.unpack_dual(bias).tangent is not None)):
        return _forward_panels(x, packed, escapes, base, bias, decode, rows, None, functional=True)
    if torch.is_grad_enabled() and (x.requires_grad or (bias is not None and bias.requires_grad)):
        return _DifferentiablePanels.apply(x, packed, escapes, base, bias, decode, rows)
    return _forward_panels(x, packed, escapes, base, bias, decode, rows, gemm)
