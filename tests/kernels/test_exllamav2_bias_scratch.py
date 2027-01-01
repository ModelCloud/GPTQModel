# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ExLlamaV2 GPTQ/AWQ bias epilogue scratch and rounding regressions.

The native GEMMs return an FP32 tensor for a biased call so the bias joins the
complete reduction before the single output cast. Folding that bias into the
call-local output removes a second full-width FP32 allocation. These tests pin
the exact rounding, the wider-bias/autograd fallbacks, and the transient
memory bound on the real CUDA extension.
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


def _bias_values(n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    # Every value is an exact multiple of 0.5, so FP16/BF16/FP32/FP64 all hold
    # it exactly and a wide bias add cannot double-round.
    values = (torch.arange(n, device=device, dtype=torch.int32) % 17 - 8).to(torch.float32) * 0.5
    return values.to(dtype=dtype)


def _build_layer(
    kind: str,
    *,
    k: int,
    n: int,
    dtype: torch.dtype,
    bias_dtype: torch.dtype | None,
    scale: float = 0.5,
    bias_values: torch.Tensor | None = None,
):
    group = 128
    if kind == "gptq":
        layer = ExllamaV2Linear(
            bits=4,
            group_size=group,
            desc_act=False,
            sym=True,
            in_features=k,
            out_features=n,
            bias=True,
            register_buffers=True,
        ).cuda().eval()
        with torch.no_grad():
            # Every 4-bit code is 8 and every zero point is 0.
            layer.qweight.fill_(0x88888888 - 2**32)
            layer.qzeros.zero_()
            layer.scales.fill_(scale)
            layer.g_idx.zero_()
    else:
        layer = AwqExllamaV2Linear(
            bits=4,
            group_size=group,
            desc_act=False,
            sym=True,
            in_features=k,
            out_features=n,
            bias=True,
            register_buffers=True,
        ).cuda().eval()
        codes = torch.full((k, n), 8, dtype=torch.int32, device="cuda")
        zeros = torch.zeros((k // group, n), dtype=torch.int32, device="cuda")
        qweight, qzeros = pack_awq(codes, zeros, 4)
        with torch.no_grad():
            layer.qweight.copy_(qweight)
            layer.qzeros.copy_(qzeros)
            layer.scales.fill_(scale)
    if bias_values is None:
        bias_values = _bias_values(n, bias_dtype, layer.bias.device)
    else:
        bias_values = bias_values.to(device=layer.bias.device, dtype=bias_dtype)
    layer.bias = bias_values
    if kind == "gptq":
        return gptqmodel_post_init(layer).eval()
    layer.post_init(ScratchSpace(layer.scratch_space_fixed(), layer.qweight.device))
    return layer.eval()


def _expected_product(k: int, scale: float) -> float:
    # codes=8, zeros=0 -> weight 8*scale; x is all ones.
    return 8.0 * scale * k


@pytest.mark.parametrize("kind", ["gptq", "awq"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bias_dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_bias_epilogue_matches_wide_oracle(kind, dtype, bias_dtype):
    k, n, m = 256, 128, 3
    layer = _build_layer(
        kind, k=k, n=n, dtype=dtype, bias_dtype=bias_dtype, scale=0.5
    )
    bias = layer.bias.detach().clone()
    x = torch.ones((m, k), dtype=dtype, device="cuda")

    with torch.inference_mode():
        actual = layer(x)

    # ExLlamaV2 GPTQ narrows an unsupported bias storage dtype to FP32 before
    # the add; AWQ keeps FP64 and promotes the FP32 result.
    if kind == "gptq" and bias.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        oracle_bias = bias.float()
    else:
        oracle_bias = bias
    expected = (
        torch.full((m, n), _expected_product(k, 0.5), dtype=torch.float64, device="cuda")
        + oracle_bias.to(torch.float64)
    ).to(dtype)
    assert actual.dtype == dtype
    assert torch.equal(actual, expected), (
        f"max diff {(actual.float() - expected.float()).abs().max().item()}"
    )


@pytest.mark.parametrize("kind", ["gptq", "awq"])
def test_bias_epilogue_keeps_cancellation_wide(kind):
    # 4096 activations of 1 with weight 16 produce 65536, which is inf in FP16;
    # a -32768 bias must still bring the result back to 32768.
    k, n, m = 4096, 128, 2
    layer = _build_layer(
        kind,
        k=k,
        n=n,
        dtype=torch.float16,
        bias_dtype=torch.float16,
        scale=2.0,
        bias_values=torch.full((n,), -32768.0),
    )
    x = torch.ones((m, k), dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        actual = layer(x)
    expected = torch.full((m, n), 32768.0, dtype=torch.float16, device="cuda")
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("kind", ["gptq", "awq"])
def test_bias_epilogue_autograd_fallback_keeps_bias_gradient(kind):
    k, n = 256, 128
    layer = _build_layer(kind, k=k, n=n, dtype=torch.float16, bias_dtype=torch.float16)
    bias = torch.nn.Parameter(
        torch.zeros(n, dtype=torch.float16, device="cuda"), requires_grad=True
    )
    layer.bias = bias
    x = torch.ones((2, k), dtype=torch.float16, device="cuda")

    out = layer(x)
    assert out.requires_grad
    out.float().sum().backward()
    assert bias.grad is not None
    torch.testing.assert_close(bias.grad, torch.full_like(bias.grad, 2.0))


@pytest.mark.parametrize("kind", ["gptq", "awq"])
def test_biased_forward_captures_and_replays(kind):
    layer = _build_layer(
        kind, k=256, n=128, dtype=torch.float16, bias_dtype=torch.float16
    )
    x = torch.randn((8, 256), dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        for _ in range(3):
            layer(x)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = layer(x)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, layer(x))
        x.copy_(torch.randn_like(x))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, layer(x))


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
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20
    del out
    return peak


@pytest.mark.parametrize("kind", ["gptq", "awq"])
def test_biased_forward_does_not_allocate_a_second_fp32_output(kind):
    # K is kept small so the extension's dense FP16 weight reconstruction is
    # negligible next to the output planes. M*N is large enough that one extra
    # FP32 output is 64 MiB and cannot hide in allocator noise.
    m, k, n = 2048, 256, 8192
    dtype = torch.float16
    layer = _build_layer(
        kind, k=k, n=n, dtype=dtype, bias_dtype=torch.float16,
        bias_values=torch.linspace(-1.0, 1.0, n, dtype=torch.float16),
    )
    x = torch.ones((m, k), dtype=dtype, device="cuda")

    peak_mib = _peak_mib(layer, x)
    fp32_out_mib = m * n * 4 / 2**20
    fp16_out_mib = m * n * 2 / 2**20
    # The wide output and the final cast are both required. A second full FP32
    # output for the bias add would add another fp32_out_mib and fail here.
    bound = fp32_out_mib + fp16_out_mib + 4.0
    assert peak_mib <= bound, (
        f"{kind} biased forward peak {peak_mib:.1f} MiB exceeds {bound:.1f} MiB; "
        "the bias add allocated a second FP32 output"
    )

    with torch.inference_mode():
        out = layer(x)
    expected = (
        torch.full((m, n), _expected_product(k, 0.5), dtype=torch.float64, device="cuda")
        + layer.bias.to(torch.float64)
    ).to(dtype)
    assert torch.equal(out, expected)


@pytest.mark.parametrize("kind", ["gptq", "awq"])
def test_fusion_view_releases_compact_weights_before_output_cast(kind):
    m, k, n = 2048, 512, 4096
    layer = _build_layer(kind, k=k, n=n, dtype=torch.float16, bias_dtype=torch.float16)
    # Recreate the strided operand views of a child of a fused projection.
    for name in ("qweight", "qzeros", "scales"):
        operand = getattr(layer, name)
        operand.data = torch.cat((operand, operand), dim=1)[:, :operand.shape[1]]
        assert not operand.is_contiguous()
    layer._fusion_native_view = True
    x = torch.ones((m, k), dtype=torch.float16, device="cuda")

    peak = _peak_mib(layer, x)
    with torch.inference_mode():
        out = layer(x)
    expected = (_expected_product(k, 0.5) + layer.bias.float()).half()
    assert torch.equal(out, expected.expand_as(out))
    # The cast overlaps the FP32 result and FP16 output. Allow half of
    # the 1 MiB packed weight for allocator rounding and small scratch.
    assert peak <= m * n * 6 / 2**20 + 0.5
