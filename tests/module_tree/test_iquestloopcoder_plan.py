# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Physical module ownership for the IQuest looped Coder definition."""

import json
from pathlib import Path

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.iquestloopcoder import IQuestLoopCoderQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.iquestloopcoder import IQuestLoopCoderConfig, IQuestLoopCoderForCausalLM


EXPECTED_BLOCKS = [
    ["input_layernorm:!"],
    ["self_attn.q", "self_attn.k", "self_attn.v", "self_attn.query_gate:!"],
    ["self_attn.out"],
    ["post_attention_layernorm:!"],
    ["mlp.gate", "mlp.up"],
    ["mlp.down"],
]


def tiny_model():
    config = IQuestLoopCoderConfig(
        vocab_size=32, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=32,
        loop_window_size=4, pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    return IQuestLoopCoderForCausalLM(config).eval()


def test_every_checkpoint_owned_weight_has_a_dense_or_quantizable_owner():
    model = tiny_model()
    wrapper = IQuestLoopCoderQModel(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    assert MODEL_MAP["iquestloopcoder"] is IQuestLoopCoderQModel
    assert wrapper.extract_layers_node() == ["model.layers"]
    quantized = {
        name for block in wrapper.simple_layer_modules(model.config, wrapper.quantize_config)
        for name in block
    }
    assert quantized == {
        "self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out",
        "mlp.gate", "mlp.up", "mlp.down",
    }
    for layer in model.model.layers:
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, key
            if spec.quantize:
                assert owner in quantized
            else:
                assert set(spec.flags) & {"!", "?"}
    assert plan.find("self_attn.query_gate").quantize is False
    assert "!" in plan.find("self_attn.query_gate").flags
    assert "!" in plan.find("input_layernorm").flags
    assert "!" in plan.find("post_attention_layernorm").flags
    assert wrapper.pre_lm_head_norm_module == "model.norm"
    assert wrapper.fusable is None
    assert wrapper.awq_fold_declarations(model.model.layers[0]) == []


def test_registered_plan_blocks_and_no_awq_fold_groups():
    fixture = json.loads(
        (Path(__file__).parent / "fixtures/registered_module_plans.json").read_text()
    )
    assert fixture["cases"]["IQuestLoopCoderQModel/gptq"]["blocks"] == EXPECTED_BLOCKS
    plan = ModulePlan.from_tree(IQuestLoopCoderQModel.module_tree)
    assert plan.find("self_attn.query_gate").quantize is False
    for name in ("self_attn.q", "self_attn.k", "self_attn.v", "mlp.gate", "mlp.up"):
        assert set(plan.find(name).flags) == {"0", "in=x"}
    for name in ("self_attn.out", "mlp.down"):
        assert plan.find(name).flags == ("1",)

    awq = json.loads((Path(__file__).parent / "fixtures/awq_fold_plans.json").read_text())
    assert awq["iquestloopcoder"]["default"]["layers"]["model.layers"][0]["groups"] == []
