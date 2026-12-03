# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from test_language_variants_local_port import VARIANTS, tiny_config

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.loader import _convert_model_with_defuser


@pytest.mark.parametrize("family", VARIANTS)
def test_decoder_weights_and_expert_owners(family, tmp_path):
    definition = MODEL_MAP[family]
    tiny_config(family).save_pretrained(tmp_path)
    config = definition.loader.load_config(tmp_path)
    with torch.device("meta"):
        model = definition.loader.from_config(config)
    if hasattr(config, "n_routed_experts"):
        assert _convert_model_with_defuser(definition, model, cleanup_original=True)
        assert len(model.model.layers[-1].mlp.experts) == config.n_routed_experts
    plan = definition(model=model, quantized=False, quantize_config=None).module_plan()
    for layer in model.model.layers:
        for name, module in layer.named_modules():
            if any(True for _ in module.parameters(recurse=False)):
                entry = plan.find(name)
                assert entry is not None, name
                assert entry.quantize == isinstance(module, torch.nn.Linear), name
