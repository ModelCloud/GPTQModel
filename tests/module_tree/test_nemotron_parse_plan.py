# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from torch import nn

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.nemotron_parse import NemotronParseQModel
from gptqmodel.models.ports.nemotron_parse.modeling import NemotronParseForConditionalGeneration
from tests.test_nemotron_parse import tiny_config


def test_nemotron_parse_decoder_projections():
    assert MODEL_MAP["nemotron_parse"] is NemotronParseQModel
    model = NemotronParseForConditionalGeneration(tiny_config())
    wrapper = NemotronParseQModel(model=model, quantized=False, quantize_config=None)
    assert wrapper.extract_layers_node() == ["decoder.layers"]
    assert "encoder" in wrapper.get_base_modules(model)
    assert "decoder" not in wrapper.get_base_modules(model)
    plan = wrapper.module_plan()
    for layer in model.decoder.layers:
        assert wrapper.awq_fold_declarations(layer) == []
        for name, module in layer.named_modules():
            if isinstance(module, (nn.Linear, nn.LayerNorm)):
                assert plan.find(name).quantize == isinstance(module, nn.Linear)
