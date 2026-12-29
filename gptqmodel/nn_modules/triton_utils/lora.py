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


@jit
def _project_vector(X, A, Projection, ROW: tl.constexpr, COL: tl.constexpr):
    rank = tl.program_id(0)
    k = tl.arange(0, 4096)
    x = tl.load(X + k).to(tl.float32)
    a = tl.load(A + k * ROW + rank * COL).to(tl.float32)
    tl.store(Projection + rank, tl.sum(x * a, axis=0))


@jit
def _add_vector(Base, Projection, B, Out):
    cols = tl.program_id(0) * 64 + tl.arange(0, 64)
    rank = tl.arange(0, 16)
    p = tl.load(Projection + rank)
    b = tl.load(B + rank[:, None] * 4096 + cols[None, :]).to(tl.float32)
    base = tl.load(Base + cols)
    tl.store(Out + cols, base + tl.sum(p[:, None] * b, axis=0))


def lora16_decode(x, base, adapter):
    """Return None unless the whole vector fits the tuned decode launch."""
    a, b = adapter.lora_A, adapter.lora_B
    if not (
        x.is_cuda and a is not None and b is not None
        and x.shape == (1, 4096) and base.numel() == 4096 and base.shape[-1] == 4096
        and a.shape == (4096, 16) and b.shape == (16, 4096)
        and x.dtype == a.dtype == b.dtype == torch.float16 and base.dtype == torch.float32
        and x.device == base.device == a.device == b.device
        and x.is_contiguous() and base.is_contiguous() and b.is_contiguous()
        and a.stride() in ((16, 1), (1, 4096))
        and adapter._lora_scale_folded and not torch.is_grad_enabled()
    ):
        return None
    adapter._align_forward_dtype(x)
    with torch.cuda.device(x.device):
        projection = base.new_empty(16)
        out = x.new_empty(base.shape)
        _project_vector[(16,)](x, a, projection, *a.stride(), num_warps=8)
        _add_vector[(64,)](base, projection, b, out, num_warps=2)
        return out
