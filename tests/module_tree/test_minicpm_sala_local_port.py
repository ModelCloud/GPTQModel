# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.minicpm_sala import (
    MiniCPMSALAQModel,
    checkpoint_key_for_load,
)
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.minicpm_sala import MiniCPMSALAConfig, MiniCPMSALAForCausalLM
from tests.test_minicpm_sala_local_port import tiny_config


FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/ports/minicpm_sala/released_config.json"


def test_released_meta_model_is_fully_owned_by_the_module_plan():
    config = MiniCPMSALAConfig.from_pretrained(FIXTURE)
    with torch.device("meta"):
        model = MiniCPMSALAForCausalLM(config)
    plan = ModulePlan.from_tree(MiniCPMSALAQModel.module_tree)
    for layer_idx, layer in enumerate(model.model.layers):
        mixer = config.mixer_types[layer_idx]
        for name in layer.state_dict():
            owner = name.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, (layer_idx, name)
            if owner.startswith(("input_layernorm", "post_attention_layernorm")):
                assert not spec.quantize
            elif owner.startswith("mlp."):
                assert spec.quantize
            elif owner.endswith(("q_norm", "k_norm", "o_norm")):
                assert not spec.quantize
                assert mixer == "lightning-attn"
            elif owner.endswith((".q", ".k", ".v", ".gate", ".out")):
                assert spec.quantize
            else:
                raise AssertionError(owner)
    assert MODEL_MAP["minicpm_sala"] is MiniCPMSALAQModel
    assert MiniCPMSALAQModel.fusable is None
    assert MiniCPMSALAQModel.pre_lm_head_norm_module == "model.final_layernorm"


@pytest.mark.parametrize("device", ["meta", "cpu"])
@pytest.mark.parametrize(
    "mixer_types",
    [
        ["minicpm4", "lightning-attn", "lightning-attn", "minicpm4"],
        ["lightning-attn", "minicpm4", "lightning-attn", "minicpm4"],
    ],
)
def test_tiny_layer_owners_and_quantization_flags(device, mixer_types):
    config = tiny_config(mixer_types=mixer_types, attention_bias=True)
    with torch.device(device):
        model = MiniCPMSALAForCausalLM(config)
    plan = ModulePlan.from_tree(MiniCPMSALAQModel.module_tree)
    quantized = {
        name
        for block in MiniCPMSALAQModel.simple_layer_modules(config, SimpleNamespace(dynamic=None))
        for name in block
    }
    for layer in model.model.layers:
        for name in layer.state_dict():
            owner = name.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, owner
            assert spec.quantize == (owner in quantized), owner
            if spec.quantize:
                assert isinstance(layer.get_submodule(owner), nn.Linear)


@pytest.mark.parametrize(
    "mixer_types",
    [
        ["minicpm4", "lightning-attn", "lightning-attn", "minicpm4"],
        ["lightning-attn", "minicpm4", "lightning-attn", "minicpm4"],
    ],
)
def test_quantization_targets_and_exclusions_are_exact(mixer_types):
    config = tiny_config(mixer_types=mixer_types, attention_bias=True)
    model = MiniCPMSALAForCausalLM(config)
    plan = ModulePlan.from_tree(MiniCPMSALAQModel.module_tree)
    blocks = MiniCPMSALAQModel.simple_layer_modules(config, SimpleNamespace(dynamic=None))
    quantized = {name for block in blocks for name in block}
    expected_targets = {
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.gate",
        "self_attn.out",
        "mlp.gate",
        "mlp.up",
        "mlp.down",
    }
    assert quantized == expected_targets

    excluded = {
        "input_layernorm",
        "post_attention_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
        "self_attn.o_norm",
    }
    for path in excluded:
        spec = plan.find(path)
        assert spec is not None, path
        assert not spec.quantize, path

    for layer_index, layer in enumerate(model.model.layers):
        layer_type = config.mixer_types[layer_index]
        for path in excluded:
            module = None
            try:
                module = layer.get_submodule(path)
            except AttributeError:
                pass
            if module is None:
                continue
            if path.endswith("_norm"):
                assert layer_type == "lightning-attn"
            assert not isinstance(module, nn.Linear)
        for path in expected_targets:
            assert isinstance(layer.get_submodule(path), nn.Linear)

    assert not isinstance(model.get_submodule("model.token_embedding"), nn.Linear)
    assert not isinstance(model.get_submodule("model.final_layernorm"), nn.Linear)
    assert isinstance(model.get_submodule("lm_head"), nn.Linear)


def test_checkpoint_key_mapping_is_bijective_for_released_layout():
    config = MiniCPMSALAConfig.from_pretrained(FIXTURE)
    with torch.device("meta"):
        model = MiniCPMSALAForCausalLM(config)
    mapping = MiniCPMSALAQModel.resolve_hf_conversion_map_reversed(model)
    from gptqmodel.weight_loader.translate import CheckpointTranslator

    for runtime_name in model.state_dict():
        released_name = CheckpointTranslator.convert_hf_checkpoint_key(runtime_name, mapping)
        assert checkpoint_key_for_load(released_name) == runtime_name
    assert checkpoint_key_for_load("model.embed_tokens.weight") == "model.token_embedding.weight"
    assert checkpoint_key_for_load("model.norm.weight") == "model.final_layernorm.weight"
    assert checkpoint_key_for_load("model.layers.0.self_attn.o_gate.weight") == "model.layers.0.self_attn.gate.weight"
    assert checkpoint_key_for_load("model.layers.1.self_attn.z_proj.weight") == "model.layers.1.self_attn.gate.weight"
    assert checkpoint_key_for_load("model.layers.0.mlp.up_proj.weight") == "model.layers.0.mlp.up.weight"


def test_awq_policy_is_plain_quantization_with_no_folds():
    config = tiny_config(mixer_types=["minicpm4", "lightning-attn"])
    model = MiniCPMSALAForCausalLM(config)
    wrapper = MiniCPMSALAQModel(model=model, quantized=False, quantize_config=None)
    assert MiniCPMSALAQModel.awq_groups_from_tree_order is False
    for layer in model.model.layers:
        assert wrapper.awq_fold_declarations(layer) == []
        assert wrapper.awq_get_modules_for_scaling(layer, {}, None) == []
