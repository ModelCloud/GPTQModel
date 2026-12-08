# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.definitions.molmo3 import Molmo3QModel
from gptqmodel.models.definitions.qwen4 import Qwen4MoeQModel, Qwen4MoeTextQModel, Qwen4QModel, Qwen4TextQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.utils.model import get_layers_with_prefixes
from tests.test_molmo3_port import tiny_molmo3_config
from tests.test_qwen4_released_ports import multimodal_config, text_config


@pytest.mark.parametrize("definition,config_factory", [
    (Qwen4QModel, lambda: multimodal_config(False)),
    (Qwen4TextQModel, lambda: text_config(False)),
    (Qwen4MoeQModel, lambda: multimodal_config(True)),
    (Qwen4MoeTextQModel, lambda: text_config(True)),
    (Molmo3QModel, tiny_molmo3_config),
])
def test_plan_covers_checkpoint_state_after_defusion(definition, config_factory):
    config = config_factory()
    with torch.device("meta"):
        model = definition.loader.from_config(config)
    if definition in (Qwen4MoeQModel, Qwen4MoeTextQModel):
        assert _convert_model_with_defuser(definition, model, cleanup_original=False)
    plan = ModulePlan.from_tree(definition.module_tree)
    quantized = {
        path for block in definition.simple_layer_modules(model.config, SimpleNamespace(dynamic=None)) for path in block
    }
    layers, _ = get_layers_with_prefixes(model, definition.extract_layers_node())
    assert layers
    for layer in layers:
        assert definition.awq_fold_declarations(None, layer) == []
        for name in layer.state_dict():
            owner = name.rsplit(".", 1)[0] if "." in name else ""
            spec = plan.find(owner or "linear_attn")
            assert spec is not None, (definition, name)
            assert spec.quantize == (owner in quantized), (definition, name)
        for path in quantized.intersection(dict(layer.named_modules())):
            assert isinstance(layer.get_submodule(path), torch.nn.Linear)
    if definition in (Qwen4MoeQModel, Qwen4MoeTextQModel):
        assert plan.is_expert("mlp.experts.3.gate_proj")
        assert not plan.is_expert("mlp.shared_expert.gate_proj")
    else:
        assert "mlp.gate_proj" in quantized
