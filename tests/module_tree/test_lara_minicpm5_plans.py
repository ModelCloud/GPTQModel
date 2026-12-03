# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoConfig

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from tests.test_lara_minicpm5_ports import MODEL_TYPES, dimensions


@pytest.mark.parametrize("family", MODEL_TYPES)
@pytest.mark.parametrize("device", ["meta", "cpu"])
def test_every_weight_has_a_module_plan_owner(tmp_path, family, device):
    definition = MODEL_MAP[family]
    AutoConfig.for_model(family, **dimensions(family)).save_pretrained(tmp_path)
    config = definition.loader.load_config(tmp_path)
    with torch.device(device):
        model = definition.loader.from_config(config)
        _convert_model_with_defuser(definition, model, cleanup_original=False)
    plan = ModulePlan.from_tree(definition.module_tree)
    quantized = {
        name for block in definition.simple_layer_modules(config, SimpleNamespace(dynamic=None)) for name in block
    }
    for layer in model.model.layers:
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0] if key.endswith((".weight", ".bias")) else key
            spec = plan.find(owner)
            assert spec is not None, owner
            assert spec.quantize == (owner in quantized), owner


def test_minicpm5_midtrain_checkpoint_shapes(tmp_path):
    # All seven public safetensors headers at ml-resources/MiniCPM5-15B-A2.5B-Midtrain,
    # d953c1a8454479e04c1b78d7d5d6667b69bf78da. Canonical JSON maps physical key to shape.
    definition = MODEL_MAP["minicpm5_moe"]
    AutoConfig.for_model("minicpm5_moe").save_pretrained(tmp_path)
    with torch.device("meta"):
        model = definition.loader.from_config(definition.loader.load_config(tmp_path))
        _convert_model_with_defuser(definition, model, cleanup_original=False)
    physical = {
        name.replace(".self_attn.q_gate_proj.", ".self_attn.q_proj."): list(weight.shape)
        for name, weight in model.state_dict().items()
    }
    digest = hashlib.sha256(json.dumps(physical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert len(physical) == 13269
    assert digest == "3f5313c42037e86d36cd8e29dd96ca0771402fd9a72d0a85944f47ffde9efcec"
