# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.phi3_v import Phi3VQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.phi3_v.modeling import Phi3VForCausalLM
from tests.test_phi3_v_local_port import tiny_config


def test_phi3_v_decoder_only():
    assert MODEL_MAP["phi3_v"] is Phi3VQModel
    model = Phi3VForCausalLM(tiny_config())
    _convert_model_with_defuser(Phi3VQModel, model, cleanup_original=False)
    wrapper = Phi3VQModel(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    assert wrapper.extract_layers_node() == ["model.layers"]
    assert "vision_tower" in wrapper.get_base_modules(model)
    assert "model" not in wrapper.get_base_modules(model)
    for layer in model.model.layers:
        assert wrapper.awq_fold_declarations(layer) == []
        for key in layer.state_dict():
            owner = key.removesuffix(".weight")
            spec = plan.find(owner)
            assert spec.quantize == (owner in {"self_attn.fused_qkv", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down"})
