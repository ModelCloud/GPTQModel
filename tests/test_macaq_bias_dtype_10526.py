# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MACaQ's FP32 bias survives module casts, direct loads and checkpoint reloads.

The bias is added after the FP32 reduction, so an FP32 checkpoint value such
as ``-257`` must not be narrowed to BF16 ``-256`` by ``Module.to`` or
``load_state_dict``.  The forward cancellation fixture would otherwise return
``0`` instead of ``-1``.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save_file

from gptqmodel.nn_modules.qlinear.macaq import MacaqLinear
from gptqmodel.quantization.macaq import macaq_quantize_weight
from gptqmodel.utils.model import load_checkpoint_in_model_then_tie_weights
from gptqmodel.weight_loader import Placement


IN_FEATURES = 32
OUT_FEATURES = 1
WIDE_BIAS = -257.0
EXPECTED = -1.0


def _layer(dtype: torch.dtype = torch.bfloat16) -> MacaqLinear:
    return MacaqLinear(
        bits=4,
        group_size=32,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        rotation="none",
        pre_mode="none",
        activation_precision="w4a16",
        dtype=dtype,
        bias=True,
    )


def _packed_layer() -> MacaqLinear:
    linear = nn.Linear(IN_FEATURES, OUT_FEATURES, bias=True)
    linear.weight.data.fill_(1.0)
    linear.bias.data.fill_(WIDE_BIAS)
    result = macaq_quantize_weight(
        linear.weight.detach(),
        torch.eye(IN_FEATURES),
        IN_FEATURES,
        rotation="none",
        pre_mode="none",
        do_flip=False,
        exp_screen=False,
    )
    layer = _layer(torch.bfloat16)
    layer.pack(linear, macaq_result=result)
    return layer


def _cancelling_input() -> torch.Tensor:
    x = torch.zeros(1, IN_FEATURES, dtype=torch.bfloat16)
    x[0, 0] = 256
    return x


class _Model(nn.Module):
    def __init__(self, layer: MacaqLinear):
        super().__init__()
        self.proj = layer

    def tie_weights(self):
        pass


def test_module_cast_preserves_fp32_bias():
    layer = _packed_layer()
    cast = layer.to(torch.bfloat16)

    assert cast.bias.dtype == torch.float32
    assert cast.bias.item() == WIDE_BIAS
    with torch.inference_mode():
        out = cast(_cancelling_input())
    assert out.dtype == torch.bfloat16
    assert out.item() == EXPECTED


def test_module_cast_keeps_activation_buffers_on_model_dtype():
    layer = MacaqLinear(
        bits=4,
        group_size=32,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        rotation="hadamard",
        pre_mode="balance",
        activation_precision="w4a16",
        dtype=torch.float32,
        bias=True,
    )
    layer.bias.data.fill_(WIDE_BIAS)
    cast = layer.to(torch.bfloat16)

    assert cast.BH.dtype == torch.bfloat16
    assert cast.pre_scale.dtype == torch.bfloat16
    assert cast.bias.dtype == torch.float32
    assert cast.bias.item() == WIDE_BIAS


@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("inference_mode", [False, True])
def test_load_state_dict_preserves_checkpoint_bias_dtype(assign, inference_mode):
    source = _packed_layer()
    state = {name: tensor.detach().clone() for name, tensor in source.state_dict().items()}
    assert state["bias"].dtype == torch.float32

    target = _layer()
    assert target.bias.dtype == torch.bfloat16
    with torch.inference_mode(inference_mode):
        target.load_state_dict(state, strict=True, assign=assign)

    assert target.bias.dtype == torch.float32
    assert target.bias.item() == WIDE_BIAS
    with torch.inference_mode():
        out = target(_cancelling_input())
    assert out.dtype == torch.bfloat16
    assert out.item() == EXPECTED


def test_checkpoint_reload_and_cast_preserve_fp32_bias(tmp_path):
    source = _packed_layer()
    checkpoint = tmp_path / "model.safetensors"
    save_file(
        {
            name: tensor.contiguous()
            for name, tensor in _Model(source).state_dict().items()
        },
        str(checkpoint),
        metadata={"format": "pt"},
    )

    target = _Model(_layer())
    load_checkpoint_in_model_then_tie_weights(
        target,
        checkpoint=str(checkpoint),
        dtype=torch.bfloat16,
        placement=Placement.single("cpu"),
    )
    target.proj.to(torch.bfloat16)

    assert target.proj.bias.dtype == torch.float32
    assert target.proj.bias.item() == WIDE_BIAS
    with torch.inference_mode():
        out = target.proj(_cancelling_input())
    assert out.dtype == torch.bfloat16
    assert out.item() == EXPECTED


def test_load_cannot_change_bias_dtype_after_forward():
    source = _packed_layer()
    target = _layer()
    state = {name: tensor.detach().clone() for name, tensor in source.state_dict().items()}
    state["bias"] = torch.full_like(state["bias"], -1.0, dtype=torch.bfloat16)
    target.load_state_dict(state, strict=True)

    with torch.inference_mode():
        target(_cancelling_input())

    with pytest.raises(RuntimeError, match="after the module's first forward"):
        target.load_state_dict(source.state_dict(), strict=True)
