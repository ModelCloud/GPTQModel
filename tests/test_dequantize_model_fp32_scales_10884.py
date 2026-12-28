# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Explicit FP32 dequantization must not round an FP16 scale product first."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from gptqmodel.nn_modules.qlinear.torch import TorchLinear, dequantize_model
from gptqmodel.quantization import FORMAT


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA or ROCm device required")
    yield request.param
    if request.param == "cuda":
        torch.cuda.synchronize()


class _Holder(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.proj = layer


def _layer(device: str, scale: float) -> TorchLinear:
    layer = TorchLinear(
        bits=4,
        group_size=64,
        desc_act=False,
        sym=True,
        in_features=64,
        out_features=32,
        bias=False,
        format=FORMAT.GPTQ_V2,
        register_buffers=True,
        compile=False,
    )
    layer.qweight.fill_(0x01234567)
    layer.qzeros.zero_()
    layer.scales.fill_(scale)
    layer.g_idx.zero_()
    layer.post_init()
    return layer.to(device).eval()


def _expected_weight(device: str, scale: float) -> torch.Tensor:
    codes = torch.tensor(
        [(0x01234567 >> (4 * (row % 8))) & 0xF for row in range(64)],
        dtype=torch.float64,
        device=device,
    )
    return (codes * scale).unsqueeze(1).expand(64, 32).to(torch.float32)


@pytest.mark.parametrize(
    "scale",
    [
        pytest.param(1 + 1 / 1024, id="unit-identity-scale"),
        pytest.param(0.5, id="exact-half-scale"),
    ],
)
def test_dequantize_model_decodes_in_requested_fp32(device, scale):
    layer = _layer(device, scale)
    expected = _expected_weight(device, scale)
    x = torch.eye(layer.in_features, dtype=torch.float32, device=device)

    with torch.no_grad():
        runtime = layer(x)
    model = _Holder(layer)
    dequantize_model(model, dtype=torch.float32)
    with torch.no_grad():
        dense = model.proj(x)

    assert model.proj.weight.dtype is torch.float32
    torch.testing.assert_close(runtime, expected, rtol=0, atol=0)
    torch.testing.assert_close(dense, expected, rtol=0, atol=0)
