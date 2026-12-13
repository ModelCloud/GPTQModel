# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

from gptqmodel.models import auto
from gptqmodel.models.definitions.qwen3_vl import Qwen3_VL_MoeQModel


def test_qwen3_vl_moe_registry_and_module_tree(tmp_path):
    from gptqmodel.models.ports.native.auto import CONFIG_MAPPING

    CONFIG_MAPPING["qwen3_vl_moe"]().save_pretrained(tmp_path)

    assert auto.MODEL_MAP["qwen3_vl_moe"] is Qwen3_VL_MoeQModel
    assert auto.check_and_get_model_definition(str(tmp_path)) is Qwen3_VL_MoeQModel


def test_qwen3_vl_moe_module_tree_expands_all_experts():
    config = SimpleNamespace(model_type="qwen3_vl_moe", text_config=SimpleNamespace(num_experts=3))
    quantize_config = SimpleNamespace(dynamic=None)

    simple = Qwen3_VL_MoeQModel.simple_layer_modules(config, quantize_config)
    simple_names = {name for block in simple for name in block}

    assert {
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.out",
        "mlp.experts.0.gate",
        "mlp.experts.1.up",
        "mlp.experts.2.down",
    } <= simple_names
    full_names = {
        name for block in Qwen3_VL_MoeQModel.full_layer_modules(config) for name in block
    }
    assert "mlp.router:!" in full_names
    assert Qwen3_VL_MoeQModel.extract_layers_node() == [
        "model.language_model.layers",
        "language_model.layers",
    ]
    assert Qwen3_VL_MoeQModel.dynamic_expert_index == "num_experts"
