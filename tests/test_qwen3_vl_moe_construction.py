# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import pytest
import torch

from gptqmodel.models.ports.native._qwen_hybrid import HybridMoE
from gptqmodel.models.ports.native.qwen3.modeling_qwen3 import Qwen3MLP
from gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock
from gptqmodel.models.ports.native.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeTalkerTextConfig
from gptqmodel.models.ports.native.qwen3_omni_moe.talker import Qwen3OmniMoeTalkerDecoderLayer
from gptqmodel.models.ports.native.qwen3_vl_moe.configuration_qwen3_vl_moe import Qwen3VLMoeTextConfig
from gptqmodel.models.ports.native.qwen3_vl_moe.modeling_qwen3_vl_moe import Qwen3VLMoeTextDecoderLayer


@pytest.mark.parametrize(
    "config_cls,layer_cls,sparse_cls",
    [
        (Qwen3VLMoeTextConfig, Qwen3VLMoeTextDecoderLayer, Qwen3MoeSparseMoeBlock),
        (Qwen3OmniMoeTalkerTextConfig, Qwen3OmniMoeTalkerDecoderLayer, HybridMoE),
    ],
    ids=["vl", "omni-talker"],
)
def test_decoder_constructs_only_the_selected_mlp(config_cls, layer_cls, sparse_cls):
    shared = {"shared_expert_intermediate_size": 32} if sparse_cls is HybridMoE else {}
    config = config_cls(
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=2,
        mlp_only_layers=[3],
        **shared,
    )

    with torch.device("meta"), patch(
        "gptqmodel.models.ports.native.qwen3_vl.modeling_qwen3_vl.Qwen3MLP", wraps=Qwen3MLP
    ) as dense:
        layers = [layer_cls(config, index) for index in range(4)]

    assert [type(layer.mlp) for layer in layers] == [Qwen3MLP, sparse_cls, Qwen3MLP, Qwen3MLP]
    assert dense.call_count == 3
    assert "mlp.gate.weight" in layers[0].state_dict()
    assert "mlp.router.weight" in layers[1].state_dict()
    assert "mlp.gate.weight" not in layers[1].state_dict()
