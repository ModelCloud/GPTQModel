# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.definitions import bert_decoders
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.bert_decoders import modeling


@pytest.mark.parametrize(
    "definition_name",
    [
        "XmodDecoderQModel",
        "RoCBertDecoderQModel",
        "MegatronBertDecoderQModel",
        "RobertaPreLayerNormDecoderQModel",
        "XLMRobertaXLDecoderQModel",
        "RemBertDecoderQModel",
        "BigBirdDecoderQModel",
        "RoFormerDecoderQModel",
        "BertDecoderQModel",
        "BertGenerationQModel",
        "CamembertDecoderQModel",
        "Data2VecTextDecoderQModel",
        "ElectraDecoderQModel",
        "ErnieDecoderQModel",
        "RobertaDecoderQModel",
        "XLMRobertaDecoderQModel",
    ],
)
def test_decoder_quantization_plan(definition_name):
    definition = getattr(bert_decoders, definition_name)
    config_cls = getattr(modeling, definition.loader.config_class.split(".")[-1])
    config = config_cls(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_hidden_layers=2,
        add_cross_attention=True,
        is_decoder=True,
    )
    if definition_name.startswith("BigBird"):
        config.attention_type = "original_full"
    with torch.device("meta"):
        model = definition.loader.from_config(config)
    plan = ModulePlan.from_tree(definition.module_tree)
    quantized = {
        name for block in definition.simple_layer_modules(config, SimpleNamespace(dynamic=None)) for name in block
    }
    layer = model.base_model.encoder.layer[0]
    for name, submodule in layer.named_modules():
        if not list(submodule.parameters(recurse=False)):
            continue
        if name.startswith("output.adapter_modules."):
            assert not plan.find("output.adapter_modules").quantize
            assert name not in quantized
            continue
        expected = isinstance(submodule, torch.nn.Linear) and not name.startswith("crossattention")
        assert plan.find(name).quantize == expected
        assert (name in quantized) == expected
    assert len(quantized) == 6
