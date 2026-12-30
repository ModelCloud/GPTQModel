# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packing a MACaQ layer rejects a source/target bias mismatch."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from gptqmodel.nn_modules.qlinear.macaq import MacaqLinear
from gptqmodel.quantization.macaq import macaq_quantize_weight


IN_FEATURES = 32
OUT_FEATURES = 1
WIDE_BIAS = -257.0


def _source(*, bias: bool) -> nn.Linear:
    linear = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=bias)
    linear.weight.data.fill_(1.0)
    if bias:
        linear.bias.data.fill_(WIDE_BIAS)
    return linear


def _result(linear: nn.Linear):
    return macaq_quantize_weight(
        linear.weight.detach(),
        torch.eye(IN_FEATURES),
        IN_FEATURES,
        rotation="none",
        pre_mode="none",
        do_flip=False,
        exp_screen=False,
    )


def _target(*, bias: bool, register_buffers: bool) -> MacaqLinear:
    return MacaqLinear(
        bits=4,
        group_size=32,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        rotation="none",
        pre_mode="none",
        activation_precision="w4a16",
        dtype=torch.bfloat16,
        bias=bias,
        register_buffers=register_buffers,
    )


@pytest.mark.parametrize("register_buffers", [True, False])
@pytest.mark.parametrize("source_bias,target_bias", [(True, False), (False, True)])
def test_pack_rejects_mismatched_bias_before_writing_buffers(source_bias, target_bias, register_buffers):
    source = _source(bias=source_bias)
    result = _result(source)
    target = _target(bias=target_bias, register_buffers=register_buffers)
    before_names = set(target._buffers)
    before = {name: tensor.clone() for name, tensor in target._buffers.items()}

    with pytest.raises(ValueError, match="bias"):
        target.pack(source, macaq_result=result)

    assert set(target._buffers) == before_names
    for name, value in before.items():
        assert torch.equal(target._buffers[name], value)


@pytest.mark.parametrize("bias", [False, True])
def test_pack_accepts_matching_bias_declaration(bias):
    source = _source(bias=bias)
    target = _target(bias=bias, register_buffers=True)
    target.pack(source, macaq_result=_result(source))

    if bias:
        assert target.bias is not None
        assert torch.equal(target.bias, source.bias)
    else:
        assert target.bias is None


def test_load_quant_result_rejects_bias_for_biasless_module_before_writing():
    source = _source(bias=True)
    target = _target(bias=False, register_buffers=True)
    before = {name: tensor.clone() for name, tensor in target._buffers.items()}

    with pytest.raises(ValueError, match="bias"):
        target.load_quant_result(_result(source), bias=source.bias)

    for name, value in before.items():
        assert torch.equal(target._buffers[name], value)


def test_load_quant_result_rejects_repacking_after_forward_before_writing():
    source = _source(bias=True)
    target = _target(bias=True, register_buffers=True)
    target.load_quant_result(_result(source), bias=source.bias.to(torch.bfloat16))

    x = torch.ones((1, IN_FEATURES), dtype=torch.bfloat16)
    expected = torch.full((1, OUT_FEATURES), -224.0, dtype=x.dtype)
    torch.testing.assert_close(target(x), expected, rtol=0, atol=0)
    before = {name: tensor.clone() for name, tensor in target.named_buffers()}

    source.weight.data.fill_(2.0)
    with pytest.raises(RuntimeError, match="first forward"):
        target.load_quant_result(_result(source), bias=source.bias)

    assert set(dict(target.named_buffers())) == before.keys()
    for name, value in before.items():
        torch.testing.assert_close(target.get_buffer(name), value, rtol=0, atol=0)
    torch.testing.assert_close(target(x), expected, rtol=0, atol=0)
