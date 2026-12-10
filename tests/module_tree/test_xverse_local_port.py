# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pinned release inventories and real dense/routed/shared XVERSE owners."""

from types import SimpleNamespace

import pytest
import torch
from awq_neutrality import _wrapper, assert_awq_folds_neutral
from torch import nn

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.xverse import XverseQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.xverse import XverseConfig, XverseForCausalLM
from gptqmodel_torch.attention_keys import canonicalize_attention_key
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf, canonicalize_moe_router
from tests.port_assets import read_port_json
from tests.test_xverse_local_port import PORT, tiny_config, tiny_model


INVENTORIES = read_port_json(PORT / "checkpoint_inventories.json")


def canonical_key(name):
    """Map a published checkpoint key to the canonical runtime key."""
    return canonicalize_checkpoint_leaf(canonicalize_moe_router(canonicalize_attention_key(name)))


@pytest.mark.parametrize("release", sorted(INVENTORIES))
def test_exact_pinned_release_keys_and_available_header_shapes(release):
    inventory = INVENTORIES[release]
    raw = dict(inventory["config"])
    raw.pop("_attn_implementation", None)
    config = XverseConfig(
        **raw,
        xverse_rope_persistent=any(k.endswith("inv_freq") for k in inventory["keys"]),
        attn_implementation="eager",
    )
    with torch.device("meta"):
        model = XverseForCausalLM(config)
    actual = {name: list(t.shape) for name, t in model.state_dict().items()}
    assert set(actual) == {canonical_key(name) for name in inventory["keys"]}
    if "state" in inventory:
        assert actual == {canonical_key(name): item["shape"] for name, item in inventory["state"].items()}
    assert all(t.device.type == "meta" for t in model.state_dict().values())
    assert len(inventory["revision"]) == 40
    assert config.xverse_rope_type == ("dynamic_256k" if release == "XVERSE-13B-256K" else "default")


@pytest.mark.parametrize("moe,shared,kv,bias", [(0, None, 1, True), (4, None, 2, False), (4, 2, 4, True)])
def test_real_every_tensor_deepest_owner_roles_exclusions_and_plan(moe, shared, kv, bias):
    config = tiny_config(
        num_experts=moe, moe_top_k=2, num_shared_experts=shared, num_key_value_heads=kv, attention_bias=bias
    )
    with torch.device("meta"):
        model = XverseForCausalLM(config)
    _convert_model_with_defuser(XverseQModel, model, cleanup_original=False)
    tree = XverseQModel._resolve_effective_module_tree(model, None)
    model.gptqmodel_effective_module_tree = tree
    assert XverseQModel._resolve_effective_module_tree(model, None) == tree
    plan = ModulePlan.from_tree(tree)
    expected = {"self_attn." + name for name in ["q", "k", "v", "out"]}
    if moe:
        expected |= {f"mlp.experts.{i}.{name}" for i in range(moe) for name in ["gate", "up", "down"]}
        if shared:
            expected |= {f"mlp.shared_experts.{name}" for name in ["gate", "up", "down"]}
    else:
        expected |= {"mlp." + name for name in ["gate", "up", "down"]}
    with XverseQModel._module_tree_context(tree):
        declared = {
            name
            for block in XverseQModel.simple_layer_modules(config, SimpleNamespace(dynamic=None))
            for name in block
        }
    assert declared == expected
    for layer in model.model.layers:
        for key in layer.state_dict():
            owner = key if key.endswith("inv_freq") else key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, key
            assert spec.quantize == (owner in expected)
            if not spec.quantize:
                assert "!" in spec.flags
        for owner in expected:
            assert isinstance(layer.get_submodule(owner), nn.Linear)
            assert plan.find(owner + ".undeclared") is None
        if moe:
            assert not plan.find("mlp.router").quantize
            assert plan.is_expert("mlp.experts.3.gate")
            assert plan.find("mlp.experts.3.gate").roles == ("gate",)
            assert plan.find("mlp.experts.3.up").roles == ("up",)
            assert plan.find("mlp.experts.3.down").roles == ("down",)
    assert MODEL_MAP["xverse"] is XverseQModel
    assert XverseQModel.fusable is None


@pytest.mark.parametrize("experts,shared,kv", [(0, None, 4), (0, None, 2), (3, None, 4), (3, 1, 2)])
def test_awq_scale_folds_preserve_real_dense_routed_and_shared_layers(experts, shared, kv):
    model = tiny_model(num_experts=experts, moe_top_k=2, num_shared_experts=shared, num_key_value_heads=kv)
    tree = XverseQModel._resolve_effective_module_tree(model, SimpleNamespace(method="awq"))
    ids = torch.tensor([[2, 4, 7, 8, 9, 5, 11, 6, 10]])

    def forward():
        return model(input_ids=ids, use_cache=False).logits

    if experts:
        mlp = [f"mlp.experts.{i}.{name}" for i in range(experts) for name in ("gate", "up")]
        mlp += ["mlp.shared_experts.gate", "mlp.shared_experts.up"] if shared else []
        down = {f"mlp.experts.{i}.up": [f"mlp.experts.{i}.down"] for i in range(experts)}
        if shared:
            down["mlp.shared_experts.up"] = ["mlp.shared_experts.down"]
    else:
        mlp, down = ["mlp.gate", "mlp.up"], {"mlp.up": ["mlp.down"]}
    expected = {
        "input_layernorm": (["self_attn.q", "self_attn.k", "self_attn.v"], []),
        "post_attention_layernorm": (mlp, ["mlp.router"] if experts else []),
        **{source: (targets, []) for source, targets in down.items()},
    }
    # GQA makes v narrower than out's input, so that fold only exists for MHA.
    if kv == model.config.num_attention_heads:
        expected["self_attn.v"] = (["self_attn.out"], [])
    # The routed root exists only in the effective tree; AWQ must still capture
    # its input so the expert gate/up group replays the whole routed block.
    wrapper = _wrapper(XverseQModel, model, tree)
    assert wrapper.awq_input_feature_aggregation("mlp") == (
        {"mode": "token_rows", "capture_root": True} if experts else {"mode": "token_rows"}
    )
    for layer in model.model.layers:
        # The production module plan is compiled from the effective (routed) tree.
        with XverseQModel._module_tree_context(tree):
            checked = assert_awq_folds_neutral(XverseQModel, model, layer, forward, tree=tree)
        assert {source: (targets, consumers) for source, targets, consumers in checked} == expected


def test_selection_is_request_local_and_central_proposal_is_exact():
    with torch.device("meta"):
        moe = XverseForCausalLM(tiny_config(num_experts=4, moe_top_k=2, num_shared_experts=1))
        dense = XverseForCausalLM(tiny_config())
    a = XverseQModel._resolve_effective_module_tree(moe, None)
    b = XverseQModel._resolve_effective_module_tree(dense, None)
    assert XverseQModel.build_layer_modules(b, include_capture_only=True) == [
        ["input_layernorm:!"],
        ["self_attn.q", "self_attn.k", "self_attn.v"],
        ["self_attn.out"],
        ["self_attn.rotary_emb.inv_freq:!"],
        ["post_attention_layernorm:!"],
        ["mlp.gate", "mlp.up"],
        ["mlp.down"],
    ]
    a[-1].clear()
    assert XverseQModel._resolve_effective_module_tree(moe, None)[-1]
    assert XverseQModel._resolve_effective_module_tree(dense, None) == b
