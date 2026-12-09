# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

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
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.experts.0.gate_proj",
        "mlp.experts.1.up_proj",
        "mlp.experts.2.down_proj",
    } <= simple_names
    full_names = {
        name for block in Qwen3_VL_MoeQModel.full_layer_modules(config) for name in block
    }
    assert "mlp.gate:!" in full_names
    assert Qwen3_VL_MoeQModel.extract_layers_node() == [
        "model.language_model.layers",
        "language_model.layers",
    ]
    assert Qwen3_VL_MoeQModel.dynamic_expert_index == "num_experts"


@pytest.mark.parametrize("options", [{}, {"norm_topk_prob": False}], ids=["default", "explicit_false"])
@torch.inference_mode()
def test_qwen3_vl_moe_checkpoint_controls_routing_normalization(tmp_path, options):
    fixture = Path(__file__).parent / "fixtures/ports/native_parity/qwen3_vl_moe.json"
    data = json.loads(fixture.read_text())["config"]
    data["text_config"].update(options)
    (tmp_path / "config.json").write_text(json.dumps(data))

    loader = Qwen3_VL_MoeQModel.loader
    model = loader.from_config(loader.load_config(tmp_path), attn_implementation="eager")
    router = model.model.language_model.layers[0].mlp.gate
    expert_logits = torch.arange(8, dtype=torch.float32)
    router.weight.zero_()
    router.weight[:, 0] = expert_logits
    hidden = torch.zeros(1, data["text_config"]["hidden_size"])
    hidden[0, 0] = 1

    _, weights, indices = router(hidden)
    expected_indices = torch.tensor([[7, 6, 5, 4]])
    expected_logits = expert_logits[expected_indices]
    expected_weights = expected_logits.softmax(dim=-1) if not options else expert_logits.softmax(dim=-1)[expected_indices]
    torch.testing.assert_close(indices, expected_indices)
    torch.testing.assert_close(weights, expected_weights)
