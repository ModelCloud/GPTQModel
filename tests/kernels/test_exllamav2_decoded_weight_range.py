# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.nn_modules.qlinear.exllamav2 import ExllamaV2Linear
from gptqmodel.nn_modules.qlinear.exllamav2_awq import AwqExllamaV2Linear
from gptqmodel.quantization.awq.utils.packing_utils import pack_awq
from gptqmodel.utils.exllamav2 import ScratchSpace
from gptqmodel.utils.model import gptqmodel_post_init


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="ExLlamaV2 GPTQ and AWQ require NVIDIA CUDA",
)
@pytest.mark.parametrize(
    ("linear", "desc_act", "bias"),
    [
        (ExllamaV2Linear, False, False),
        (ExllamaV2Linear, True, True),
        (AwqExllamaV2Linear, False, False),
        (AwqExllamaV2Linear, False, True),
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("scale", [1.0, 32768.0])
def test_exllamav2_decoded_weight_range(linear, desc_act, bias, dtype, scale):
    k, n = 256, 128
    layer = linear(
        bits=4, group_size=128, desc_act=desc_act, sym=False, in_features=k, out_features=n,
        bias=bias, register_buffers=True,
    ).cuda().eval()
    device = layer.scales.device
    rows = torch.arange(k, device=device, dtype=torch.int32)
    cols = torch.arange(n, device=device, dtype=torch.int32)
    groups = rows % 2 if desc_act else rows // 128
    zeros = 5 + (torch.arange(2, device=device)[:, None] + cols[None, :]) % 5
    codes = zeros[groups] + ((rows[:, None] + cols[None, :]) % 7 - 3)
    scales = (torch.tensor([1.0, 0.5], device=device)[:, None] * scale).expand(2, n)
    with torch.no_grad():
        if isinstance(layer, ExllamaV2Linear):
            bits = torch.arange(8, device=device) * 4
            layer.qweight.copy_((codes.reshape(-1, 8, n) << bits[None, :, None]).sum(dim=1))
            layer.qzeros.copy_((zeros.reshape(2, -1, 8) << bits).sum(dim=2))
            layer.g_idx.copy_(groups)
        else:
            qweight, qzeros = pack_awq(codes.to(torch.int32), zeros.to(torch.int32), 4)
            layer.qweight.copy_(qweight)
            layer.qzeros.copy_(qzeros)
        layer.scales.copy_(scales)
        if bias:
            layer.bias.fill_(-32768.0 if scale > 1.0 else -0.5)
        if isinstance(layer, ExllamaV2Linear):
            layer = gptqmodel_post_init(layer, use_act_order=desc_act)
        else:
            layer.post_init(ScratchSpace(layer.scratch_space_fixed(), device))

    x = torch.zeros((129, k), dtype=dtype, device=device)
    x[::2, 3] = 0.25
    x[1::2, 134] = -0.25
    expected = x.double() @ ((codes - zeros[groups]).double() * scales[groups].double())
    if bias:
        expected += layer.bias.double()
    expected = expected.to(dtype)
    with torch.inference_mode():
        for batch in (1, 129):
            actual = layer(x[:batch])
            assert actual.dtype == dtype
            torch.testing.assert_close(actual, expected[:batch], rtol=0, atol=0)


def _steady_state_biased_layer():
    k, n, group = 256, 128, 128
    layer = ExllamaV2Linear(
        bits=4, group_size=group, desc_act=False, sym=False, in_features=k,
        out_features=n, bias=True, register_buffers=True,
    ).cuda().eval()
    device = layer.scales.device
    rows = torch.arange(k, device=device, dtype=torch.int32)
    cols = torch.arange(n, device=device, dtype=torch.int32)
    groups = rows // group
    zeros = 5 + ((torch.arange(k // group, device=device)[:, None] + cols[None, :]) % 5)
    codes = zeros[groups] + ((rows[:, None] + cols[None, :]) % 7 - 3)
    with torch.no_grad():
        shifts = torch.arange(8, device=device) * 4
        layer.qweight.copy_((codes.reshape(-1, 8, n) << shifts[None, :, None]).sum(dim=1))
        layer.qzeros.copy_((zeros.reshape(k // group, -1, 8) << shifts).sum(dim=2))
        layer.g_idx.copy_(groups)
        layer.scales.fill_(0.5)
        layer.bias.copy_(torch.linspace(-2.0, 2.0, n, device=device, dtype=torch.float16))
    return gptqmodel_post_init(layer, use_act_order=False).eval()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="ExLlamaV2 GPTQ requires NVIDIA CUDA",
)
def test_bias_epilogue_does_not_copy_the_bias_to_fp32_each_forward():
    """The wide output already makes the bias add FP32; no copy is needed.

    A per-forward ``bias.to(dtype=float32)`` shows up as a second
    ``aten::_to_copy`` (the first one is the final FP32-to-FP16 output cast).
    """

    layer = _steady_state_biased_layer()
    x = torch.randn(1, 256, device="cuda", dtype=torch.float16)
    fp16_bias = layer.bias.detach().clone()

    with torch.inference_mode():
        layer(x)
        torch.cuda.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as profile:
            actual = layer(x)
        copies = sum(
            event.count
            for event in profile.key_averages()
            if event.key == "aten::_to_copy"
        )
        assert copies == 1, f"expected only the output cast, got {copies} _to_copy ops"

        # Widening the stored FP16 bias in-register must equal an FP32 bias.
        layer.bias.data = fp16_bias.to(torch.float32)
        widened = layer(x)
        layer.bias.data = fp16_bias

    assert actual.dtype == torch.float16
    assert torch.equal(actual, widened)
