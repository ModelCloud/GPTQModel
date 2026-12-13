# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for GGUF Torch FP32 decode range guard under autocast (#8155)."""

import pytest
import torch

from gptqmodel.nn_modules.qlinear.gguf import GGUFTorchLinear


def _wide_q8_0_layer(
    device: torch.device,
    *,
    bias_value: float | None,
    scale: float = 16384.0,
    code: int = 8,
):
    layer = GGUFTorchLinear(
        bits=8,
        group_size=-1,
        desc_act=False,
        sym=True,
        in_features=32,
        out_features=32,
        bias=bias_value is not None,
        gguf_format="q8_0",
    ).to(device)
    block = torch.zeros(34, dtype=torch.uint8)
    block[:2] = torch.tensor([scale], dtype=torch.float16).view(torch.uint8)
    block[2] = code
    with torch.no_grad():
        layer.qweight.copy_(block.expand_as(layer.qweight))
        if bias_value is not None:
            layer.bias.fill_(bias_value)
    return layer


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize(
    ("activation_value", "bias_value"),
    [
        (0.25, None),
        (0.25, -128.0),
        (0.75, -65536.0),
    ],
    ids=["no_bias", "small_bias", "wide_bias_cancellation"],
)
@pytest.mark.parametrize("autocast_enabled", [False, True])
def test_gguf_torch_cuda_fp16_autocast_preserves_fp32_decode_range(
    activation_value, bias_value, autocast_enabled
):
    device = torch.device("cuda:0")
    layer = _wide_q8_0_layer(device, bias_value=bias_value).eval()
    x = torch.zeros((1, 32), device=device, dtype=torch.float16)
    x[0, 0] = activation_value

    assert layer._use_fp32_gguf_weight(x.dtype, device=device)
    assert not layer._should_use_fused_k_forward(x)

    ref_val = 16384.0 * 8 * activation_value + (0.0 if bias_value is None else bias_value)
    expected = torch.full((1, 32), ref_val, device=device, dtype=torch.float64).to(torch.float16)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=autocast_enabled):
        actual = layer(x)

    assert actual.dtype == torch.float16
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("bias_value", [None, -128.0], ids=["no_bias", "with_bias"])
@pytest.mark.parametrize("autocast_enabled", [False, True])
def test_gguf_torch_cpu_autocast_preserves_fp32_decode_range(bias_value, autocast_enabled):
    device = torch.device("cpu")
    layer = _wide_q8_0_layer(device, bias_value=bias_value).eval()
    layer.gguf_fused_cpu_max_rows = 0
    x = torch.zeros((1, 32), device=device, dtype=torch.float16)
    x[0, 0] = 0.25

    assert layer._use_fp32_gguf_weight(x.dtype, device=device)
    assert not layer._should_use_fused_k_forward(x)

    ref_val = 16384.0 * 8 * 0.25 + (0.0 if bias_value is None else bias_value)
    expected = torch.full((1, 32), ref_val, device=device, dtype=torch.float64).to(torch.float16)

    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast_enabled):
        actual = layer(x)

    assert actual.dtype == torch.float16
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
