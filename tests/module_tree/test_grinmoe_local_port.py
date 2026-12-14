# SPDX-License-Identifier: Apache-2.0
"""Checkpoint-owned inventory and consumers of the actual local GRIN-MoE."""

import hashlib

import pytest
import torch
from awq_neutrality import assert_awq_folds_neutral

from gptqmodel.looper.module_looper import ModuleLooper
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.grinmoe import GrinMoeQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.grinmoe.configuration_grinmoe import GRINMoEConfig
from gptqmodel.quantization import QuantizeConfig
from gptqmodel_torch.checkpoint_keys import canonicalize_moe_router
from tests.test_grinmoe_local_port import tiny_config, tiny_model


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize("bias,kv_heads,experts", [(True, 1, 2), (False, 2, 3), (True, 4, 4)])
def test_actual_checkpoint_owners_plan_roles_lifecycle_and_looper(device, bias, kv_heads, experts):
    config = tiny_config(attention_bias=bias, lm_head_bias=bias, num_key_value_heads=kv_heads,
                         num_local_experts=experts)
    with torch.device(device):
        model = GrinMoeQModel.loader.from_config(config)
    _convert_model_with_defuser(GrinMoeQModel, model, cleanup_original=False)
    qcfg = QuantizeConfig(group_size=8, offload_to_disk=False)
    wrapper = GrinMoeQModel(model=model, quantized=False, quantize_config=qcfg)
    assert MODEL_MAP["grinmoe"] is GrinMoeQModel
    assert {k for k, v in MODEL_MAP.items() if v is GrinMoeQModel} == {"grinmoe"}
    plan = wrapper.module_plan()
    expected_quantized = {f"self_attn.{name}" for name in ("q", "k", "v", "out")}
    expected_quantized |= {f"block_sparse_moe.experts.{i}.{name}" for i in range(experts)
                           for name in ("gate", "up", "down")}
    expected_nonquantized = {"input_layernorm", "post_attention_layernorm", "block_sparse_moe.router"}
    declared = {name for block in wrapper.simple_layer_modules(config, qcfg) for name in block}
    assert declared == expected_quantized
    awq_declared = {name for block in wrapper.simple_layer_modules(config, qcfg, is_awq_quantize=True)
                    for name in block}
    assert awq_declared == expected_quantized
    for layer in model.model.layers:
        owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
        assert owners == expected_quantized | expected_nonquantized
        for owner in owners:
            spec = plan.find(canonicalize_moe_router(owner))
            assert spec is not None and spec.template.count(".") == owner.count(".")
            assert spec.quantize == (owner in expected_quantized)
            if not spec.quantize:
                assert "!" in spec.flags
        hooks = wrapper.moe_lifecycle_hooks
        block = hooks.get_moe_block(layer, wrapper)
        assert block is layer.block_sparse_moe
        assert hooks.get_experts_module(block, wrapper) is block.experts
        assert hooks.gate_proj_name == "gate" and hooks.up_proj_name == "up" and hooks.down_proj_name == "down"
    for path, role in (("self_attn.q", "q"), ("self_attn.k", "k"),
                       ("self_attn.v", "v"), ("self_attn.out", "o"),
                       ("block_sparse_moe.experts.0.gate", "gate"),
                       ("block_sparse_moe.experts.0.up", "up"),
                       (f"block_sparse_moe.experts.{experts - 1}.down", "down")):
        assert plan.find(path).roles == (role,)
    assert plan.find("block_sparse_moe.router").quantize is False
    assert plan.find("block_sparse_moe.gate") is None
    assert plan.find("block_sparse_moe.experts.0.gate.undeclared") is None
    assert plan.find("pretend_self_attn.q") is None
    assert plan.find("block_sparse_moe.experts_extra.0.gate") is None
    looper = ModuleLooper.__new__(ModuleLooper)
    looper.gptq_model = wrapper
    assert looper._extract_moe_group_key("block_sparse_moe.experts.0.gate") == "block_sparse_moe.experts.0"
    assert looper._extract_moe_group_key("self_attn.q") is None


@pytest.mark.parametrize("kv_heads", [2, 4])
def test_awq_scale_folds_preserve_real_layer_output(kv_heads):
    # The SparseMixer router reads the post-attention norm output; the fold
    # rescales its input columns, so routing logits and the output are unchanged.
    model = tiny_model(hidden_size=32, intermediate_size=64, num_key_value_heads=kv_heads)
    ids = torch.tensor([[1, 4, 7, 8, 9, 5, 3, 6]])

    def forward():
        return model(input_ids=ids, use_cache=False).logits

    experts = model.config.num_local_experts
    for layer in model.model.layers:
        checked = assert_awq_folds_neutral(GrinMoeQModel, model, layer, forward)
        groups = {source: (targets, consumers) for source, targets, consumers in checked}
        assert groups["input_layernorm"][0] == ["self_attn.q", "self_attn.k", "self_attn.v"]
        assert groups["post_attention_layernorm"] == (
            [f"block_sparse_moe.experts.{i}.{name}" for i in range(experts) for name in ("gate", "up")],
            ["block_sparse_moe.router"],
        )
        for i in range(experts):
            assert groups[f"block_sparse_moe.experts.{i}.up"][0] == [f"block_sparse_moe.experts.{i}.down"]
        # GQA makes v_proj narrower than o_proj's input, so that fold only exists for MHA.
        assert ("self_attn.v" in groups) == (kv_heads == model.config.num_attention_heads)
        if kv_heads == model.config.num_attention_heads:
            assert groups["self_attn.v"][0] == ["self_attn.out"]
        assert len(groups) == 2 + experts + int(kv_heads == model.config.num_attention_heads)


def test_exact_published_checkpoint_key_inventory_on_real_meta_model():
    # Pinned Microsoft checkpoint index, not an inventory generated by ModulePlan.
    config = GRINMoEConfig(
        vocab_size=32064, hidden_size=4096, intermediate_size=6400, num_hidden_layers=32,
        num_attention_heads=32, num_key_value_heads=8, num_local_experts=16,
        max_position_embeddings=4096, rope_theta=10000.0, sliding_window=2047,
        attention_bias=True, lm_head_bias=True,
    )
    with torch.device("meta"):
        model = GrinMoeQModel.loader.from_config(config)
    # The runtime is canonical (``router`` / ``gate/up/down``); the published
    # checkpoint index keeps the released ``gate`` and ``w1/w3/w2`` spellings.
    state = {GrinMoeQModel.checkpoint_key_for_save(name): value for name, value in model.state_dict().items()}
    keys = sorted(state)
    assert len(keys) == 1957
    assert hashlib.sha256("\n".join(keys).encode()).hexdigest() == CHECKPOINT_KEYS_SHA256
    assert state["model.layers.0.self_attn.q.weight"].shape == (4096, 4096)
    assert state["model.layers.0.self_attn.k.weight"].shape == (1024, 4096)
    assert state["model.layers.31.block_sparse_moe.experts.15.w1.weight"].shape == (6400, 4096)
    assert state["model.layers.31.block_sparse_moe.experts.15.w2.weight"].shape == (4096, 6400)
    assert state["model.layers.0.block_sparse_moe.gate.weight"].shape == (16, 4096)
    assert state["lm_head.bias"].shape == (32064,)
    assert all(value.device.type == "meta" for value in state.values())


CHECKPOINT_KEYS_SHA256 = "63dd0becb39817edce0816c2eda1b0700d48b7d6ff1b5283392f80684ae4b442"


def test_checkpoint_router_spelling_maps_both_ways():
    released = "model.layers.0.block_sparse_moe.gate.weight"
    canonical = "model.layers.0.block_sparse_moe.router.weight"
    assert GrinMoeQModel.checkpoint_key_for_load(released) == canonical
    assert GrinMoeQModel.checkpoint_key_for_save(canonical) == released
    # GPT-QModel-written checkpoints already use the canonical spelling.
    assert GrinMoeQModel.checkpoint_key_for_load(canonical) == canonical
    assert GrinMoeQModel.checkpoint_key_for_save(released) == released
    # Routed experts keep their existing w1/w3/w2 conversion.
    assert GrinMoeQModel.checkpoint_key_for_load(
        "model.layers.0.block_sparse_moe.experts.0.w1.weight"
    ) == "model.layers.0.block_sparse_moe.experts.0.gate.weight"
