# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Rank-16 LoRA inference epilogue. See docs/torch-streaming-decode-dtype.md."""

import torch
import triton.language as tl

from gptqmodel.utils.triton_jit import jit


@jit
def _lora16_kernel(Base, Projection, B, Out, N: tl.constexpr, STRIDE: tl.constexpr):
    block = tl.program_id(0)
    rows = (block // (N // 64)) * 32 + tl.arange(0, 32)
    cols = (block % (N // 64)) * 64 + tl.arange(0, 64)
    rank = tl.arange(0, 16)
    p = tl.load(Projection + rows[:, None] * 16 + rank[None, :])
    b = tl.load(B + rank[:, None] * STRIDE + cols[None, :]).to(tl.float32)
    base = tl.load(Base + rows[:, None] * N + cols[None, :])
    delta = tl.dot(p, b, input_precision="ieee")
    tl.store(Out + rows[:, None] * STRIDE + cols[None, :], base + delta)


def lora16_into(base, projection, b, out):
    """Finish one whole tile, using the parent column pitch for B and output."""
    rows, cols = base.shape
    if not (
        rows and cols and rows % 32 == cols % 64 == 0
        and base.is_cuda and base.device == projection.device == b.device == out.device
        and base.dtype == projection.dtype == torch.float32
        and out.dtype == b.dtype == torch.float16
        and base.is_contiguous() and projection.is_contiguous()
        and projection.shape == (rows, 16) and b.shape == (16, cols)
        and out.shape == base.shape and b.stride() == out.stride()
        and out.stride(1) == 1 and out.stride(0) >= cols
        and rows * out.stride(0) < 2**31
        and not torch.is_grad_enabled()
    ):
        raise ValueError("Invalid rank-16 LoRA inference tile")
    with torch.cuda.device(base.device):
        _lora16_kernel[(rows // 32 * (cols // 64),)](
            base, projection, b, out, cols, out.stride(0), num_warps=2
        )
