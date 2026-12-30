# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bound ExLlamaV2 transient dense-fallback scratch.

The native extension reconstructs a dense weight tile for prefill above
``MAX_Q_GEMM_ROWS`` and for non-FP16 activations.  Reconstructing the whole
matrix makes peak memory grow with ``in_features * out_features`` even when
the output is small.  These tests pin the bounded column/row tiles and verify
that the tiled reconstruction and projection remain bitwise equal to an
independent Torch oracle.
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
_K = 4096
_N = 4096
_GROUP = 128


def _fixture(
    kind: str,
    *,
    dtype: torch.dtype,
    bias: bool,
    rows: int,
    out_features: int = _N,
):
    device = torch.device("cuda")
    rows_idx = torch.arange(_K, device=device, dtype=torch.int32)
    cols_idx = torch.arange(out_features, device=device, dtype=torch.int32)
    groups = rows_idx // _GROUP
    zeros = torch.full((_K // _GROUP, out_features), 2, dtype=torch.int32, device=device)
    codes = 1 + ((rows_idx[:, None] + cols_idx[None, :]) % 3)
    scales = torch.full((_K // _GROUP, out_features), 0.5, dtype=torch.float16, device=device)

    if kind == "gptq":
        layer = (
            ExllamaV2Linear(
                bits=4,
                group_size=_GROUP,
                desc_act=False,
                sym=True,
                in_features=_K,
                out_features=out_features,
                bias=bias,
                register_buffers=True,
            )
            .cuda()
            .eval()
        )
        bits = torch.arange(8, device=device, dtype=torch.int32) * 4
        with torch.no_grad():
            layer.qweight.copy_((codes.reshape(-1, 8, out_features) << bits[None, :, None]).sum(dim=1))
            layer.qzeros.copy_((zeros.reshape(_K // _GROUP, -1, 8) << bits).sum(dim=2))
            layer.scales.copy_(scales)
            layer.g_idx.copy_(groups)
            if bias:
                layer.bias.copy_((torch.arange(out_features, device=device, dtype=torch.float32) % 5 - 2) * 0.5)
        layer = gptqmodel_post_init(layer).eval()
    else:
        layer = (
            AwqExllamaV2Linear(
                bits=4,
                group_size=_GROUP,
                desc_act=False,
                sym=True,
                in_features=_K,
                out_features=out_features,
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
                layer.bias.copy_((torch.arange(out_features, device=device, dtype=torch.float32) % 5 - 2) * 0.5)
        layer.post_init(ScratchSpace(layer.scratch_space_fixed(), layer.qweight.device))
        layer = layer.eval()

    x = torch.zeros((rows, _K), dtype=dtype, device=device)
    selected = torch.arange(0, _K, 64, device=device)
    for row in range(rows):
        signs = 1 - 2 * ((torch.arange(selected.numel(), device=device) + row) % 2)
        x[row, selected] = signs.to(dtype)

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
@pytest.mark.parametrize("bias", [False, True])
def test_fp16_prefill_dense_fallback_bounds_weight_scratch(kind, bias):
    layer, x, expected = _fixture(kind, dtype=torch.float16, bias=bias, rows=64)
    with torch.inference_mode():
        actual = layer(x)
    assert torch.equal(actual, expected), (actual - expected).abs().max().item()

    peak = _peak_mib(layer, x)
    # A whole FP16 weight for this 4096x4096 layer is 32 MiB.  The bounded
    # 16 MiB reconstruction tile plus the required output stays under 24 MiB.
    assert peak <= 24.0, f"{kind} FP16 prefill peak {peak:.1f} MiB exceeds 24.0 MiB"


@pytest.mark.parametrize("kind", ["gptq", "awq"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bias", [False, True])
def test_non_fp16_dense_fallback_bounds_weight_scratch(kind, dtype, bias):
    # 4096 x 8192 makes the whole FP32 reconstruction 128 MiB, so a 64 MiB
    # weight tile is distinguishable from the old full-matrix allocation.
    layer, x, expected = _fixture(kind, dtype=dtype, bias=bias, rows=4, out_features=8192)
    with torch.inference_mode():
        actual = layer(x)
    assert torch.equal(actual, expected), (actual - expected).abs().max().item()

    peak = _peak_mib(layer, x)
    # A bounded 64 MiB tile plus cuBLAS's ~8 MiB workspace stays under 80 MiB.
    assert peak <= 80.0, f"{kind} {dtype} peak {peak:.1f} MiB exceeds 80.0 MiB"


@pytest.mark.parametrize("kind", ["gptq", "awq"])
@pytest.mark.parametrize(
    ("dtype", "rows"),
    [(torch.float16, 64), (torch.bfloat16, 4)],
)
def test_dense_fallback_captures_and_replays(kind, dtype, rows):
    layer, x, _ = _fixture(kind, dtype=dtype, bias=True, rows=rows)
    with torch.inference_mode():
        for _ in range(3):
            layer(x)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = layer(x)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, layer(x))

        x.copy_(torch.randn_like(x))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, layer(x))
