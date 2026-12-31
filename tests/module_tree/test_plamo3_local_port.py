# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PLaMo 3 module ownership, fusion policy and plain-AWQ policy."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.plamo3 import Plamo3QModel
from gptqmodel.models.fusable import require_fusable_config
from gptqmodel.models.ports.plamo3 import Plamo3Config, Plamo3ForCausalLM
from gptqmodel.quantization.config import AWQConfig
from gptqmodel.utils.load_policy import PlacementConfig


FIXTURE = Path(__file__).resolve().parents[2] / "tests/fixtures/cleanroom/plamo3"
MODULE_FIXTURES = Path(__file__).parent / "fixtures"


def _fixture_config(prefix: str) -> Plamo3Config:
    return Plamo3Config(
        **json.loads((FIXTURE / f"{prefix}-config.json").read_text(encoding="utf-8"))
    )


def test_registration_fusion_policy_and_awq_policy():
    assert MODEL_MAP["plamo3"] is Plamo3QModel
    assert Plamo3QModel.fusable is None
    assert Plamo3QModel.pre_lm_head_norm_module == "model.final_layernorm"
    assert Plamo3QModel.rotary_embedding == "model.rotary_emb"
    assert Plamo3QModel.loader.config_class.endswith("Plamo3Config")
    assert Plamo3QModel.loader.model_class.endswith("Plamo3ForCausalLM")
    assert Plamo3QModel.loader.tokenizer_class.endswith("Plamo3Tokenizer")
    with pytest.raises(ValueError):
        require_fusable_config(Plamo3QModel, "plamo3")

    fixture = json.loads((MODULE_FIXTURES / "fusable_models.json").read_text())
    assert fixture["models"]["plamo3"]["definition"] == "Plamo3QModel"

    fold_fixture = json.loads((MODULE_FIXTURES / "awq_fold_plans.json").read_text())
    groups = fold_fixture["plamo3"]["default"]["layers"]["model.layers"]
    assert groups == [{"layers": "0-31", "groups": []}]


def test_registered_module_plan_fixture_matches_definition():
    fixture = json.loads(
        (MODULE_FIXTURES / "registered_module_plans.json").read_text()
    )
    assert fixture["models"]["plamo3"] == "Plamo3QModel"
    expected = fixture["cases"]["Plamo3QModel/gptq"]
    tree = Plamo3QModel.module_tree
    with Plamo3QModel._module_tree_context(tree):
        assert Plamo3QModel.extract_layers_node() == expected["layers"]
        assert (
            Plamo3QModel.build_layer_modules(tree, include_capture_only=True)
            == expected["blocks"]
        )
    assert expected["layers"] == ["model.layers"]


@pytest.mark.parametrize("prefix", ["1", "2"])
def test_every_layer_weight_owner_has_the_exact_plan_spec(prefix):
    config = _fixture_config(prefix)
    model = Plamo3ForCausalLM(config).eval()
    wrapper = Plamo3QModel(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    declared = [
        entry
        for block in wrapper.simple_layer_modules(
            config, SimpleNamespace(method="gptq", dynamic=None)
        )
        for entry in block
    ]

    quantized_owners = {
        "self_attn.fused_qkv",
        "self_attn.out",
        "mlp.fused_gate_up",
        "mlp.down",
    }
    norm_owners = {
        "input_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
        "post_attn_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    }
    for layer_index, layer in enumerate(model.model.layers):
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, (prefix, layer_index, key)
            assert not spec.capture_only
            if owner in quantized_owners:
                assert spec.quantize
                assert owner in declared
            else:
                assert owner in norm_owners, owner
                assert not spec.quantize
                assert "!" in spec.flags
            assert plan.find(owner + ".undeclared") is None
        assert wrapper.awq_fold_declarations(layer) == []
        assert wrapper.awq_get_modules_for_scaling(layer, {}, {}) == []

    assert set(declared) == quantized_owners
    assert plan.find("mlp.fused_gate_up.undeclared") is None
    assert plan.find("self_attn.out.undeclared") is None


@pytest.mark.parametrize("prefix", ["1", "2"])
def test_awq_plain_policy_for_each_layout(prefix):
    config = _fixture_config(prefix)
    model = Plamo3ForCausalLM(config).eval()
    wrapper = Plamo3QModel(
        model=model,
        quantized=False,
        quantize_config=AWQConfig(bits=4, group_size=16, placement=PlacementConfig(device="cpu")),
    )
    for layer in model.model.layers:
        assert wrapper.awq_fold_declarations(layer) == []
        features = {
            "self_attn.fused_qkv": torch.zeros(2, config.hidden_size),
            "self_attn.out": torch.zeros(2, config.attn_heads * config.head_dim),
            "mlp.fused_gate_up": torch.zeros(2, config.hidden_size),
            "mlp.down": torch.zeros(2, config.intermediate_size),
        }
        assert wrapper.awq_get_modules_for_scaling(layer, features, {}) == []
