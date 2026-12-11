# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint inventories are independent of the definition's projection tree."""

import json

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.qwen3 import Qwen3QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key
from tests.port_assets import read_port_json
from tests.test_qwen3_local_port import FIXTURES, asset, tiny_config


QUANTIZED = {
    "self_attn.q",
    "self_attn.k",
    "self_attn.v",
    "self_attn.out",
    "mlp.gate",
    "mlp.up",
    "mlp.down",
}
DENSE = {"self_attn.q_norm", "self_attn.k_norm", "input_layernorm", "post_attention_layernorm"}


@pytest.mark.parametrize("family,count", [("marin", 707), ("qwen3", 311)])
def test_all_released_header_keys_and_shapes_equal_exact_native_meta(family, count):
    config = Qwen3Config.from_dict(json.loads(asset(family, "config.json")))
    inventory = read_port_json(FIXTURES / f"{family}-headers.json")
    assert len(inventory) == count
    with torch.device("meta"):
        model = Qwen3ForCausalLM(config)
    actual = {
        canonicalize_checkpoint_key(name): list(tensor.shape)
        for name, tensor in model.state_dict().items()
    }
    assert actual == {canonicalize_checkpoint_key(name): info["shape"] for name, info in inventory.items()}
    plan = ModulePlan.from_tree(Qwen3QModel.module_tree)
    for name in actual:
        if not name.startswith("model.layers."):
            assert name in {"model.token_embedding.weight", "model.norm.weight", "lm_head.weight"}
            continue
        owner = name.split(".", 3)[3].rsplit(".", 1)[0]
        spec = plan.find(owner)
        assert spec is not None, name
        assert spec.quantize == (owner in QUANTIZED)
        if owner in DENSE:
            assert "!" in spec.flags
    del model


@pytest.mark.parametrize(
    "kv_heads,bias,device,head_dim", [(1, False, "meta", 10), (2, True, "cpu", 8), (4, False, "cpu", 10)]
)
def test_native_layout_live_owners_and_alias_contract(kv_heads, bias, device, head_dim):
    config = tiny_config(num_key_value_heads=kv_heads, attention_bias=bias, head_dim=head_dim)
    with torch.device(device):
        model = Qwen3QModel.loader.from_config(config)
    plan = ModulePlan.from_tree(Qwen3QModel.module_tree)
    for layer in model.model.layers:
        for name in layer.state_dict():
            owner = name.rsplit(".", 1)[0]
            assert owner in QUANTIZED | DENSE
            spec = plan.find(owner)
            assert spec is not None
            assert spec.quantize == (owner in QUANTIZED)
            assert layer.get_submodule(owner).weight.device.type == device
        assert layer.self_attn.q_norm.weight.shape == (head_dim,)
        assert layer.self_attn.k.weight.shape == (kv_heads * head_dim, 32)
    assert MODEL_MAP["marin"] is MODEL_MAP["qwen3"] is Qwen3QModel
    assert Qwen3QModel.simple_layer_modules(config, None) == [
        ["self_attn.q", "self_attn.k", "self_attn.v"],
        ["self_attn.out"],
        ["mlp.gate", "mlp.up"],
        ["mlp.down"],
    ]
    assert plan.find("self_attn.q_projection") is None
    assert plan.find("self_attn.q_norm.undeclared") is None
