# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Staged GSQ RTN must not deep-copy the whole decoder block (#7913).

RTN only reads the selected projection and quantizes a private FP32 working
copy.  The initializer used to deep-copy the entire decoder block eagerly,
keeping a full duplicate resident until it returned.
"""

import copy

import torch

from gptqmodel import OffloadConfig
from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaDecoderLayer
from gptqmodel.quantization import gsq_training


def _layer():
    return LlamaDecoderLayer(
        LlamaConfig(
            hidden_size=512,
            intermediate_size=2048,
            num_attention_heads=8,
            num_key_value_heads=4,
            num_hidden_layers=1,
        ),
        0,
    ).eval()


def test_rtn_initializer_reads_the_live_layer_without_copying_it(monkeypatch):
    layer = _layer()
    source_before = {name: value.detach().clone() for name, value in layer.state_dict().items()}

    original_deepcopy = copy.deepcopy
    copied_layers = []

    def traced_deepcopy(value, *args, **kwargs):
        if value is layer:
            copied_layers.append(value)
        return original_deepcopy(value, *args, **kwargs)

    monkeypatch.setattr(copy, "deepcopy", traced_deepcopy)

    initializers, _ = gsq_training.initialize_llama_gptq(
        layer,
        [(torch.zeros(1, 2, 512), {})],
        bits=4,
        group_size=128,
        projections=["self_attn.k"],
        initializer="rtn",
    )

    assert copied_layers == []
    for name, value in layer.state_dict().items():
        assert torch.equal(value, source_before[name]), name

    weight, scales = initializers["self_attn.k"]
    assert weight.shape == layer.self_attn.k.weight.shape
    assert scales.shape == (weight.shape[0], weight.shape[1] // 128)
    assert torch.isfinite(weight).all()
    assert torch.isfinite(scales).all()


def test_rtn_initializer_matches_a_direct_rtn_fit():
    from gptqmodel.quantization.config import RTNConfig
    from gptqmodel.quantization.rtn import RTN

    layer = _layer()
    initializers, _ = gsq_training.initialize_llama_gptq(
        layer,
        [(torch.zeros(1, 2, 512), {})],
        bits=4,
        group_size=128,
        projections=["self_attn.k"],
        initializer="rtn",
    )

    expected_weight, expected_scales, *_ = RTN(
        layer.self_attn.k,
        RTNConfig(bits=4, group_size=128, sym=True, desc_act=False, offload=OffloadConfig(enabled=False)),
    ).quantize()

    weight, scales = initializers["self_attn.k"]
    assert torch.equal(weight, expected_weight)
    assert torch.equal(scales, expected_scales)
