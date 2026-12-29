# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Torch INT8 dequantization must preserve the model dtype and config."""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from gptqmodel.nn_modules.qlinear.torch_int8 import TorchInt8Linear, dequantize_model
from gptqmodel.quantization import FORMAT


pytestmark = [pytest.mark.cpu]


def _pack_words(words: torch.Tensor) -> torch.Tensor:
    return (
        (words[..., 0] << 0)
        | (words[..., 1] << 8)
        | (words[..., 2] << 16)
        | (words[..., 3] << 24)
    ).to(torch.int32).contiguous()


def _make_layer(
    *,
    in_features: int = 64,
    out_features: int = 32,
    group_size: int = 32,
    seed: int = 10882,
    large_scale: bool = False,
    bias: torch.Tensor | None = None,
) -> tuple[TorchInt8Linear, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    pack_factor = 4
    padded_in = -(-in_features // pack_factor) * pack_factor
    padded_out = -(-out_features // pack_factor) * pack_factor
    num_groups = -(-in_features // group_size)

    codes = torch.randint(0, 256, (padded_in, out_features), generator=generator)
    zeros = torch.randint(0, 256, (num_groups, padded_out), generator=generator)
    zeros[:, :out_features] = torch.randint(0, 256, (num_groups, out_features), generator=generator)
    scales = (torch.rand(num_groups, out_features, generator=generator) * 0.01 + 1e-3).half()
    if large_scale:
        scales[0, 0] = 1024
    groups = torch.arange(in_features) // group_size
    expected = (codes[:in_features] - zeros[groups, :out_features]).double() * scales[groups].double()

    layer = TorchInt8Linear(
        bits=8,
        group_size=group_size,
        sym=False,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=bias is not None,
        format=FORMAT.GPTQ_V2,
    )
    state = {
        "qweight": _pack_words(
            codes.reshape(padded_in // pack_factor, pack_factor, out_features).permute(0, 2, 1)
        ),
        "qzeros": _pack_words(zeros.reshape(num_groups, padded_out // pack_factor, pack_factor)),
        "scales": scales,
        "g_idx": groups.to(torch.int32),
    }
    if bias is not None:
        state["bias"] = bias
    layer.load_state_dict(state, strict=True)
    layer.post_init()
    return layer.eval(), expected.T


class _Container(nn.Module):
    def __init__(self, layer: TorchInt8Linear, dtype: torch.dtype):
        super().__init__()
        self.config = types.SimpleNamespace(quantization_config={"quant_method": "gptq"})
        self.norm = nn.LayerNorm(layer.in_features, dtype=dtype)
        self.proj = layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(x))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_dequantize_model_uses_model_compute_dtype(dtype):
    layer, expected = _make_layer()
    model = _Container(layer, dtype)
    x = torch.randn(4, layer.in_features, dtype=dtype)

    before = model(x)
    assert before.dtype is dtype

    dequantize_model(model)

    assert type(model.proj) is nn.Linear
    assert model.proj.weight.dtype is dtype
    assert model.proj.bias is None
    torch.testing.assert_close(model.proj.weight.detach(), expected.to(dtype), rtol=0, atol=0)
    assert not hasattr(model.config, "quantization_config")

    after = model(x)
    assert after.dtype is dtype
    assert torch.isfinite(after).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_dequantize_model_explicit_dtype(dtype):
    bias = torch.linspace(-1, 1, 32, dtype=torch.float16)
    layer, expected = _make_layer(out_features=bias.numel(), bias=bias)
    model = nn.Sequential(layer)

    dequantize_model(model, dtype=dtype)

    assert type(model[0]) is nn.Linear
    assert model[0].weight.dtype is dtype
    torch.testing.assert_close(model[0].weight.detach(), expected.to(dtype), rtol=0, atol=0)
    torch.testing.assert_close(model[0].bias.detach(), bias.to(dtype), rtol=0, atol=0)
    output = model(torch.randn(3, layer.in_features, dtype=dtype))
    assert output.dtype is dtype


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("cold", [False, True], ids=["runtime", "released-cold"])
def test_dequantize_model_widens_before_scaling(dtype, cold):
    layer, expected = _make_layer(large_scale=True)
    assert layer.qweight is None
    assert layer.int8_module is not None
    assert expected.abs().max() > torch.finfo(torch.float16).max
    if cold:
        layer.clear_weight_cache()
        assert layer.int8_module is None
    model = nn.Sequential(layer)

    dequantize_model(model, dtype=dtype)

    assert layer.qweight is None
    torch.testing.assert_close(model[0].weight.detach(), expected.to(dtype), rtol=0, atol=0)
    inputs = torch.eye(layer.in_features, dtype=dtype)
    torch.testing.assert_close(model(inputs), expected.T.to(dtype), rtol=0, atol=0)


def test_dequantize_model_without_config_keeps_plain_module():
    layer, _ = _make_layer()
    model = nn.Sequential(layer)

    result = dequantize_model(model, dtype=torch.float32)

    assert result is model
    assert type(model[0]) is nn.Linear
    assert model[0].weight.dtype is torch.float32


def test_dequantize_model_preserves_config_without_quantization_config():
    layer, _ = _make_layer()
    model = nn.Sequential(layer)
    model.config = types.SimpleNamespace(model_type="test")
    config = model.config

    dequantize_model(model, dtype=torch.float32)

    assert model.config is config
    assert not hasattr(config, "quantization_config")
