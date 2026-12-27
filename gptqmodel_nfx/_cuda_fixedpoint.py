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
        extra_ldflags=["-lcublas", "-lcublasLt"],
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
        result = _module().fixedpoint_mm(x.resolve_neg().contiguous(), weight.resolve_neg(), out)
        if result is not None:
            return result if bias is None else result.add_(bias)
    if out is None:
        return torch.nn.functional.linear(x, weight, bias)
    torch.mm(x, weight.T, out=out)
    return out if bias is None else out.add_(bias)


def digit_linear(layer, x, *, width=256, batch=64):
    """Try exact 84-bit operand digits in bounded Ada panels."""
    from ._nf57_digits import accumulate

    x = x.resolve_neg().contiguous()
    invalid = x.new_zeros(1, dtype=torch.int32)
    output = x.new_empty((x.shape[0], layer.out_features))
    decode = layer.load_kernel().decode57_bits
    product = _module().digit_mm
    for inputs, result in zip(x.split(batch), output.split(batch)):
        if not accumulate(layer, inputs, result, invalid, width, decode, product):
            return None
    if invalid.item():
        return None
    return output if layer.bias is None else output.add_(layer.bias)
