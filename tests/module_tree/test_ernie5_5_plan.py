# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ERNIE 5.5 Flash module-plan and policy admission tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gptqmodel import GPTQModel, PlacementConfig
from gptqmodel.models.definitions.ernie5_5 import Ernie5_5QModel
from gptqmodel.models.fusable import require_fusable_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.ernie5_5.gptq import _quantizable_path


FIXTURES = Path(__file__).parent / "fixtures"


def _plan():
    tree = Ernie5_5QModel._resolve_effective_module_tree(
        SimpleNamespace(), SimpleNamespace(method="gptq")
    )
    return tree, ModulePlan.from_tree(tree)


def test_registered_plan_and_fusion_inventory_entries():
    registered = json.loads((FIXTURES / "registered_module_plans.json").read_text())
    fusable = json.loads((FIXTURES / "fusable_models.json").read_text())
    awq = json.loads((FIXTURES / "awq_fold_plans.json").read_text())
    assert registered["models"]["ernie5_5_moe"] == "Ernie5_5QModel"
    assert "Ernie5_5QModel/gptq" in registered["cases"]
    assert fusable["models"]["ernie5_5_moe"]["definition"] == "Ernie5_5QModel"
    assert "profiles" not in fusable["models"]["ernie5_5_moe"]
    assert awq["ernie5_5_moe"] == {}
    assert Ernie5_5QModel.fusable is None
    with pytest.raises(ValueError):
        require_fusable_config(Ernie5_5QModel, "ernie5_5_moe")


def test_plan_preserves_structural_weights_and_quantizes_projection_roles():
    _, plan = _plan()
    quantized = (
        "self_attn.wq_a",
        "self_attn.wq_b",
        "self_attn.wkv",
        "self_attn.wkv_a",
        "self_attn.wkv_b",
        "self_attn.wo_a",
        "self_attn.wo_b",
        "mlp.gate",
        "mlp.up",
        "mlp.down",
        "mlp.fc1_latent_proj",
        "mlp.fc2_latent_proj",
        "mlp.shared_experts.gate",
        "mlp.experts.7.gate",
    )
    for path in quantized:
        spec = plan.find(path)
        assert spec is not None, path
        assert spec.quantize, path
    preserved = (
        "input_layernorm",
        "post_attn_layernorm",
        "attn_hc",
        "ffn_hc",
        "self_attn.gate",
        "self_attn.indexer.wq_b",
        "self_attn.indexer.k_norm",
        "self_attn.indexer.wk",
        "self_attn.compressor.norm",
        "mlp.router.weight",
        "mlp.latent_norm",
    )
    for path in preserved:
        spec = plan.find(path)
        assert spec is not None, path
        assert not spec.quantize, path
    assert plan.is_expert("mlp.experts.7.gate")
    assert plan.is_expert("mlp.experts.7.down")
    assert plan.find("mtp.layers.0.self_attn.wq_a") is None


def test_draft_layers_are_declared_out_of_model():
    assert Ernie5_5QModel.out_of_model_tensors == {"prefixes": ["mtp"]}


def test_loaded_decoder_weights_match_plan_and_gptq_targets():
    checkpoint = FIXTURES.parents[1] / "fixtures" / "cleanroom" / "ernie5_5" / "2"
    wrapper = GPTQModel.load(checkpoint, placement=PlacementConfig(device="cpu"), backend="torch")
    plan = wrapper.module_plan()
    simple = {
        name for block in wrapper.simple_layer_modules(wrapper.model.config, None) for name in block
    }
    for index, layer in enumerate(wrapper.model.layers):
        planned = set()
        for key, value in layer.state_dict().items():
            owner = key if plan.find(key) is not None else key.rpartition(".")[0]
            entry = plan.find(owner)
            assert entry is not None and not value.is_meta, (index, key)
            assert entry.quantize == _quantizable_path(f"layers.{index}.{owner}"), owner
            if entry.quantize:
                planned.add(owner)
            else:
                assert "!" in entry.flags, owner
        assert planned == {name for name in simple if name in dict(layer.named_modules())}

    assert plan.moe_roots()[0].template == "mlp"
    assert plan.expert_root("mlp.experts.2.gate") == "mlp.experts.2"
    assert plan.shared_expert_containers() == ("mlp.shared_experts",)
    assert plan.find("self_attn.compressor.wkv.undeclared") is None
