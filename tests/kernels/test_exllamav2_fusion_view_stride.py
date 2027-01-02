# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ExLlamaV2 fused-view operand binding without per-forward compact copies.

A fused projection leaves each source module holding row-major column slices
of the fused packed tensors.  The native descriptor binds those slices through
their row strides, so a fallback forward does not copy the packed weight.
These tests pin bitwise parity against contiguous operands and an independent
FP64 oracle over decode and prefill row counts, and bound the transient memory.
"""

from __future__ import annotations

import gc

import pytest
import torch

from gptqmodel.nn_modules.qlinear.exllamav2 import ExllamaV2Linear
from gptqmodel.nn_modules.qlinear.exllamav2_awq import AwqExllamaV2Linear
from gptqmodel.quantization.awq.utils.packing_utils import pack_awq
from gptqmodel.utils.exllamav2 import ScratchSpace
from gptqmodel.utils.model import gptqmodel_post_init


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="ExLlamaV2 GPTQ and AWQ require NVIDIA CUDA",
)

_MIB = 1024 * 1024


def _fixture(
    kind: str,
    *,
    k: int,
    n: int,
    dtype: torch.dtype,
    rows: int,
    strided: bool,
    bias: bool = False,
    exact: bool = False,
):
    device = torch.device("cuda")
    group = 128
    rows_idx = torch.arange(k, device=device, dtype=torch.int32)
    cols_idx = torch.arange(n, device=device, dtype=torch.int32)
    groups = rows_idx // group
    zeros = torch.full((k // group, n), 2, dtype=torch.int32, device=device)
    codes = 1 + ((rows_idx[:, None] + cols_idx[None, :]) % 5)
    scales = torch.full((k // group, n), 0.5, dtype=torch.float16, device=device)

    if kind == "gptq":
        layer = (
            ExllamaV2Linear(
                bits=4,
                group_size=group,
                desc_act=False,
                sym=True,
                in_features=k,
                out_features=n,
                bias=bias,
                register_buffers=True,
            )
            .cuda()
            .eval()
        )
        bit_shifts = torch.arange(8, device=device, dtype=torch.int32) * 4
        with torch.no_grad():
            layer.qweight.copy_(
                (codes.reshape(-1, 8, n) << bit_shifts[None, :, None]).sum(dim=1)
            )
            layer.qzeros.copy_((zeros.reshape(k // group, -1, 8) << bit_shifts).sum(dim=2))
            layer.scales.copy_(scales)
            layer.g_idx.copy_(groups)
            if bias:
                layer.bias.copy_(
                    (torch.arange(n, device=device, dtype=torch.float32) % 5 - 2) * 0.5
                )
        layer = gptqmodel_post_init(layer).eval()
    else:
        layer = (
            AwqExllamaV2Linear(
                bits=4,
                group_size=group,
                desc_act=False,
                sym=True,
                in_features=k,
                out_features=n,
                bias=bias,
                register_buffers=True,
            )
            .cuda()
            .eval()
        )
        qweight, qzeros = pack_awq(codes, zeros, 4)
        with torch.no_grad():
            layer.qweight.copy_(qweight)
            layer.qzeros.copy_(qzeros)
            layer.scales.copy_(scales)
            if bias:
                layer.bias.copy_(
                    (torch.arange(n, device=device, dtype=torch.float32) % 5 - 2) * 0.5
                )
        layer.post_init(ScratchSpace(layer.scratch_space_fixed(), layer.qweight.device))
        layer = layer.eval()

    if strided:
        # Model the row-major column slices a fused projection binds into its
        # source modules.  Each slice starts at column zero of a wider base so
        # its row stride differs from its logical width.
        qweight = layer.qweight
        qzeros = layer.qzeros
        scales = layer.scales
        base_weight = torch.empty((qweight.shape[0], n * 2), dtype=qweight.dtype, device=device)
        base_weight[:, :n].copy_(qweight)
        layer.qweight = base_weight[:, :n]
        base_zeros = torch.empty((qzeros.shape[0], qzeros.shape[1] * 2), dtype=qzeros.dtype, device=device)
        base_zeros[:, : qzeros.shape[1]].copy_(qzeros)
        layer.qzeros = base_zeros[:, : qzeros.shape[1]]
        base_scales = torch.empty((scales.shape[0], n * 2), dtype=scales.dtype, device=device)
        base_scales[:, :n].copy_(scales)
        layer.scales = base_scales[:, :n]
        layer._fusion_native_view = True

    if exact:
        selected = torch.arange(0, k, 64, device=device)
        x = torch.zeros((rows, k), dtype=dtype, device=device)
        for row in range(rows):
            signs = 1 - 2 * ((torch.arange(selected.numel(), device=device) + row) % 2)
            x[row, selected] = signs.to(dtype)
    else:
        x = torch.randn((rows, k), dtype=torch.float32, device=device).to(dtype)

    weight = (codes - zeros[groups]).to(torch.float64) * scales[groups].to(torch.float64)
    expected = x.to(torch.float64) @ weight
    if bias:
        expected = expected + layer.bias.to(torch.float64)
    expected = expected.to(dtype)
    return layer, x, expected


def _peak_mib(layer, x) -> float:
    with torch.inference_mode():
        layer(x)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with torch.inference_mode():
        out = layer(x)
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / _MIB
    del out
    return peak


@pytest.mark.parametrize("kind", ["gptq", "awq"])
@pytest.mark.parametrize("rows", [1, 4, 16, 50, 64, 512, 2048])
def test_strided_operands_match_contiguous_bitwise(kind, rows):
    k, n = 512, 768
    strided, x, _ = _fixture(kind, k=k, n=n, dtype=torch.float16, rows=rows, strided=True)
    contiguous, _, _ = _fixture(kind, k=k, n=n, dtype=torch.float16, rows=rows, strided=False)
    with torch.inference_mode():
        actual = strided(x)
        expected = contiguous(x)
    assert torch.equal(actual, expected), (actual - expected).abs().max().item()


@pytest.mark.parametrize("kind", ["gptq", "awq"])
@pytest.mark.parametrize("rows", [1, 16, 50, 64, 512, 2048])
def test_strided_operands_match_fp64_oracle(kind, rows):
    k, n = 512, 768
    layer, x, expected = _fixture(
        kind, k=k, n=n, dtype=torch.float16, rows=rows, strided=True, exact=True
    )
    with torch.inference_mode():
        actual = layer(x)
    assert torch.equal(actual, expected), (actual.float() - expected.float()).abs().max().item()


@pytest.mark.parametrize("kind", ["gptq", "awq"])
def test_strided_bf16_operands_match_contiguous_bitwise(kind):
    k, n = 512, 768
    strided, x, _ = _fixture(kind, k=k, n=n, dtype=torch.bfloat16, rows=64, strided=True)
    contiguous, _, _ = _fixture(kind, k=k, n=n, dtype=torch.bfloat16, rows=64, strided=False)
    with torch.inference_mode():
        actual = strided(x)
        expected = contiguous(x)
    assert torch.equal(actual, expected), (actual.float() - expected.float()).abs().max().item()


@pytest.mark.parametrize("kind", ["gptq", "awq"])
def test_fused_view_decode_does_not_copy_packed_weight(kind):
    k, n = 4096, 11008
    layer, x, _ = _fixture(kind, k=k, n=n, dtype=torch.float16, rows=1, strided=True)
    peak = _peak_mib(layer, x)
    # The packed weight is 21.5 MiB.  The bounded split accumulator and output
    # stay below 6 MiB; a per-forward compact copy would add the full weight.
    assert peak <= 6.0, f"{kind} strided decode peak {peak:.1f} MiB exceeds 6.0 MiB"


@pytest.mark.parametrize("kind", ["gptq", "awq"])
def test_fused_view_prefill_does_not_copy_packed_weight(kind):
    k, n = 4096, 8192
    layer, x, _ = _fixture(kind, k=k, n=n, dtype=torch.float16, rows=512, strided=True)
    peak = _peak_mib(layer, x)
    # The bounded dense fallback and required output fit under 34 MiB; a
    # per-forward compact copy of the 16 MiB packed weight would exceed it.
    assert peak <= 34.0, f"{kind} strided prefill peak {peak:.1f} MiB exceeds 34.0 MiB"
