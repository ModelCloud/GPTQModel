# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Module-plan, AWQ and fusion policy checks for IQuest-Q1."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.iquest_q1 import IQuestQ1QModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.iquest_q1 import IQuestQ1Config, IQuestQ1ForCausalLM


ROOT = Path(__file__).parents[2]
FIXTURE = ROOT / "tests" / "fixtures" / "cleanroom" / "iquest_q1"


def _config() -> IQuestQ1Config:
    payload = json.loads((FIXTURE / "config.json").read_text())
    return IQuestQ1Config(**payload)


def _tiny_model():
    model = IQuestQ1ForCausalLM(_config()).eval()
    assert _convert_model_with_defuser(IQuestQ1QModel, model, cleanup_original=False)
    return model


def test_registry_and_plan_blocks_match_fixture():
    assert MODEL_MAP["iquest_q1"] is IQuestQ1QModel
    fixture = json.loads(
        (Path(__file__).parent / "fixtures/registered_module_plans.json").read_text()
    )
    assert fixture["models"]["iquest_q1"] == "IQuestQ1QModel"
    expected = fixture["cases"]["IQuestQ1QModel/gptq"]
    blocks = IQuestQ1QModel.build_layer_modules(
        IQuestQ1QModel.module_tree, include_capture_only=True
    )
    assert blocks == expected["blocks"]
    assert IQuestQ1QModel.extract_layers_node() == ["model.layers"]


def test_every_checkpoint_owned_weight_has_an_owner():
    model = _tiny_model()
    wrapper = IQuestQ1QModel(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    config = model.config

    quantized = {
        name
        for block in wrapper.simple_layer_modules(config, wrapper.quantize_config)
        for name in block
    }
    expected = {
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.out",
        "mlp.gate",
        "mlp.up",
        "mlp.down",
        *{
            f"mlp.experts.{expert}.{projection}"
            for expert in range(16)
            for projection in ("gate", "up", "down")
        },
    }
    assert quantized == expected

    for layer in model.model.layers:
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0] if key.endswith((".weight", ".bias")) else key
            spec = plan.find(owner)
            assert spec is not None, key
            if spec.quantize:
                assert owner in quantized, key
            else:
                assert set(spec.flags) & {"!", "?"}, key

    for path in (
        "input_layernorm",
        "post_self_attn_layernorm",
        "post_attention_layernorm",
        "post_feedforward_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
        "self_attn.sink_key",
        "mlp.router",
    ):
        spec = plan.find(path)
        assert spec is not None and not spec.quantize, path
        assert "!" in spec.flags, path
    assert "norm" in plan.find("input_layernorm").flags
    assert "norm" in plan.find("self_attn.q_norm").flags
    assert "norm" in plan.find("post_feedforward_layernorm").flags
    assert plan.find("self_attn.q").quantize
    assert plan.find("mlp.experts.7.down").quantize

    for undeclared in (
        "self_attn.undeclared",
        "self_attn.sink_key_extra",
        "mlp.experts.0.gate.extra",
        "mlp.router_extra",
        "input_layernorm_extra",
    ):
        assert plan.find(undeclared) is None, undeclared

    assert wrapper.pre_lm_head_norm_module == "model.norm"
    assert wrapper.fusable is None
    assert all(wrapper.awq_fold_declarations(layer) == [] for layer in model.model.layers)


def test_fusion_and_awq_fixtures_document_policy():
    fusable = json.loads(
        (Path(__file__).parent / "fixtures/fusable_models.json").read_text()
    )
    row = fusable["models"]["iquest_q1"]
    assert row["definition"] == "IQuestQ1QModel"
    assert "profiles" not in row
    assert row["reason"]

    awq = json.loads(
        (Path(__file__).parent / "fixtures/awq_fold_plans.json").read_text()
    )
    layers = awq["iquest_q1"]["default"]["layers"]["model.layers"]
    assert layers
    assert all(row["groups"] == [] for row in layers)
    assert IQuestQ1QModel.awq_fold_declarations(None, None) == []


def test_plan_has_single_dense_and_moe_owners():
    plan = ModulePlan.from_tree(IQuestQ1QModel.module_tree)
    assert plan.find("mlp.gate").quantize
    assert plan.find("mlp.experts.0.gate").quantize
    assert plan.find("mlp.router").quantize is False
    assert plan.find("mlp").capture_only
    assert plan.is_moe("mlp")
    assert plan.is_expert("mlp.experts.0.gate")


def test_full_release_meta_inventory():
    config = IQuestQ1Config(**json.loads((FIXTURE / "release_config.json").read_text()))
    released = json.loads((FIXTURE / "release_index.json").read_text())
    with torch.device("meta"):
        model = IQuestQ1ForCausalLM(config)

    names = set()
    state = model.state_dict()
    for name in state:
        if name.endswith((".experts.gate", ".experts.up")):
            names.add(name.rsplit(".", 1)[0] + ".fc")
        elif name.endswith(".experts.down"):
            names.add(name.rsplit(".", 1)[0] + ".proj")
        else:
            names.add(IQuestQ1QModel.dense_export_key(name))
    assert names == set(released["weight_map"])
    assert sum(2 * tensor.numel() for tensor in state.values()) == released["metadata"]["total_size"]
