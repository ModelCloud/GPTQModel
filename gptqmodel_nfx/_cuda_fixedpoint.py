# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""CUDA 13.4+ cuBLAS dynamic fixed-point FP64 inference."""

from functools import lru_cache

import torch

from ._ext import source_root


@lru_cache(maxsize=1)
def _module():
    from torch.utils.cpp_extension import load

    return load(
        name="gptqmodel_nfx_cublas",
        sources=[str(source_root() / "nfx_cublas.cu")],
        extra_ldflags=["-lcublas"],
        verbose=False,
    )


def linear(x, weight, bias, *, out=None, fixedpoint=True):
    # Dynamic emulation can evaluate the exponent range at runtime. Keep CUDA
    # graph capture on the existing native implementation.
    if (
        fixedpoint
        and torch.version.cuda
        and tuple(map(int, torch.version.cuda.split(".")[:2])) >= (13, 4)
        and not torch.cuda.is_current_stream_capturing()
        and not (torch.is_grad_enabled() and (x.requires_grad or (bias is not None and bias.requires_grad)))
    ):
        result = _module().fixedpoint_mm(x.contiguous(), weight, out)
        if result is not None:
            return result if bias is None else result.add_(bias)
    if out is None:
        return torch.nn.functional.linear(x, weight, bias)
    torch.mm(x, weight.T, out=out)
    return out if bias is None else out.add_(bias)


def _forward_panels(x, packed, escapes, base, bias, decode, rows, fixedpoint):
    m, k = x.shape
    out = x.new_empty((m, packed.shape[0]))
    x = x.contiguous()
    for start in range(0, packed.shape[0], rows):
        stop = min(start + rows, packed.shape[0])
        weight = decode(packed[start:stop], escapes, base, stop - start, k).view(torch.float64)
        panel_bias = None if bias is None else bias[start:stop]
        linear(x, weight, panel_bias, out=out[:, start:stop], fixedpoint=fixedpoint)
        # Release before allocating the next panel on the caller's stream.
        del weight
    return out


class _DifferentiablePanels(torch.autograd.Function):
    """Save packed weights for the input gradient and reconstruct one panel at a time."""

    @staticmethod
    def forward(ctx, x, packed, escapes, base, bias, decode, rows):
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(packed, escapes)
            ctx.decode, ctx.base, ctx.rows, ctx.k = decode, base, rows, x.shape[1]
        return _forward_panels(x, packed, escapes, base, bias, decode, rows, False)

    @staticmethod
    def backward(ctx, grad_out):
        grad_x = None
        if ctx.needs_input_grad[0]:
            packed, escapes = ctx.saved_tensors
            grad_x = grad_out.new_zeros((grad_out.shape[0], ctx.k))
            for start in range(0, packed.shape[0], ctx.rows):
                stop = min(start + ctx.rows, packed.shape[0])
                weight = ctx.decode(packed[start:stop], escapes, ctx.base, stop - start, ctx.k).view(torch.float64)
                grad_x.addmm_(grad_out[:, start:stop], weight)
                del weight
        grad_bias = grad_out.sum(0) if ctx.needs_input_grad[4] else None
        return grad_x, None, None, None, grad_bias, None, None


def packed_linear(x, packed, escapes, base, bias, decode, fixedpoint):
    n = packed.shape[0]
    # At large M, keep the decoded panel near the bytes saved by the NF57
    # encoding. At small M, 1024 output rows give cuBLAS enough independent
    # blocks to fill Ada. All panel starts remain four-byte aligned.
    rows = 1024 if x.shape[0] < 512 else max(64, min(896, (n // 9 // 64) * 64))
    if torch.is_grad_enabled() and (x.requires_grad or (bias is not None and bias.requires_grad)):
        return _DifferentiablePanels.apply(x, packed, escapes, base, bias, decode, rows)
    return _forward_panels(x, packed, escapes, base, bias, decode, rows, fixedpoint)
