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


@pytest.mark.parametrize(
    ("model_class", "options", "expected_digest"),
    [
        (
            modeling.ElectraForCausalLM,
            {"vocab_size": 32000, "embedding_size": 768},
                "a7478275d86086fa03407b58a6c2f73483227dbd68c7332505a05b9bc87f415a",
        ),
        (
            modeling.CamembertForCausalLM,
            {
                "vocab_size": 32005,
                "max_position_embeddings": 514,
                "type_vocab_size": 1,
                "layer_norm_eps": 1e-5,
                "bos_token_id": 5,
                "eos_token_id": 6,
            },
                "ee3386e589c06a76d890e3d420a398b96c5705233906c39f7d38875a6e914ad8",
        ),
    ],
)
def test_trained_checkpoint_tensor_inventory(model_class, options, expected_digest):
    import hashlib
    import json

    with torch.device("meta"):
        model = model_class(model_class.config_class(is_decoder=True, **options))
    # The publisher stores one tensor per tied group in safetensors.
    parameters = model.state_dict()
    for alias, source in model._tied_weights_keys.items():
        assert model.get_parameter(alias) is model.get_parameter(source)
        del parameters[alias]
    shapes = sorted((k, list(v.shape)) for k, v in parameters.items())
    assert hashlib.sha256(json.dumps(shapes).encode()).hexdigest() == expected_digest
