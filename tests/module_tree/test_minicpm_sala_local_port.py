# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniCPM-SALA released inventory, module-plan ownership, and AWQ policy."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.models.definitions.minicpm_sala import MiniCPMSALAQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.local import LocalModelLoader
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.minicpm_sala import (
    MiniCPMSALAConfig,
    MiniCPMSALAForCausalLM,
)
from gptqmodel.weight_loader.translate import CheckpointTranslator


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "cleanroom" / "minicpm_sala"
RELEASE_DIGEST = "596564e1ac0a3c8f2cc5f206433d9a899eb61a25ebc50941576b04b9d5aa040b"
RELEASED_FULL_LAYERS = (0, 9, 16, 17, 22, 29, 30, 31)


def _fixture_config(case):
    return MiniCPMSALAConfig(**json.loads((FIXTURES / case / "config.json").read_text()))


def _release_config():
    mixers = ["lightning-attn"] * 32
    for layer in RELEASED_FULL_LAYERS:
        mixers[layer] = "minicpm4"
    return MiniCPMSALAConfig(
        vocab_size=73448,
        hidden_size=4096,
        intermediate_size=16384,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=128,
        lightning_nh=32,
        lightning_nkv=32,
        lightning_head_dim=128,
        initializer_range=0.1,
        max_position_embeddings=524288,
        eos_token_id=[2, 73440],
        pad_token_id=2,
        tie_word_embeddings=False,
        scale_emb=12,
        scale_depth=1.4,
        dim_model_base=256,
        attn_use_rope=False,
        attn_use_output_gate=True,
        qk_norm=True,
        use_output_norm=True,
        use_output_gate=True,
        mixer_types=mixers,
    )


def test_definition_loader_and_registration_contract():
    assert isinstance(MiniCPMSALAQModel.loader, LocalModelLoader)
    assert MiniCPMSALAQModel.loader.processor_class is None
    assert MiniCPMSALAQModel.loader.tokenizer_class is None
    assert MiniCPMSALAQModel.require_trust_remote_code is False
    assert MiniCPMSALAQModel.fusable is None
    assert MiniCPMSALAQModel.pre_lm_head_norm_module == "model.final_layernorm"
    assert MiniCPMSALAQModel.rotary_embedding == "model.rotary_emb"


def test_release_inventory_count_elements_and_digest():
    with torch.device("meta"):
        model = MiniCPMSALAForCausalLM(_release_config())
    mapping = MiniCPMSALAQModel.resolve_hf_conversion_map_reversed(model)
    released = {}
    for runtime, tensor in model.state_dict().items():
        name = CheckpointTranslator.convert_hf_checkpoint_key(runtime, mapping)
        released[name] = list(tensor.shape)
    assert len(released) == 395
    assert sum(torch.tensor(shape).prod().item() if shape else 1 for shape in released.values()) == 9477203968
    digest = hashlib.sha256(
        json.dumps(dict(sorted(released.items())), separators=(",", ":")).encode()
    ).hexdigest()
    assert digest == RELEASE_DIGEST
    assert released["model.embed_tokens.weight"] == [73448, 4096]
    assert released["model.norm.weight"] == [4096]
    assert released["lm_head.weight"] == [73448, 4096]
    assert released["model.layers.0.self_attn.o_gate.weight"] == [4096, 4096]
    assert released["model.layers.1.self_attn.z_proj.weight"] == [4096, 4096]
    assert released["model.layers.1.self_attn.o_norm.weight"] == [4096]


@pytest.mark.parametrize("case", ("hybrid", "sparse", "grouped"))
def test_real_weight_owners_resolve_to_exact_module_plan(case):
    config = _fixture_config(case)
    with torch.device("cpu"):
        model = MiniCPMSALAForCausalLM(config)
    _convert_model_with_defuser(MiniCPMSALAQModel, model, cleanup_original=False)
    wrapper = MiniCPMSALAQModel(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    declared = {
        name
        for group in wrapper.simple_layer_modules(
            config, SimpleNamespace(dynamic=None)
        )
        for name in group
    }
    for layer in model.model.layers:
        actual_linears = {
            name.rsplit(".", 1)[0]
            for name, _ in layer.named_parameters()
            if name.endswith(".weight")
            and isinstance(layer.get_submodule(name.rsplit(".", 1)[0]), nn.Linear)
        }
        if layer.layer_type == "full_attention":
            expected_linears = {
                "self_attn.q",
                "self_attn.k",
                "self_attn.v",
                "self_attn.out",
                "mlp.gate",
                "mlp.up",
                "mlp.down",
            }
            if config.attn_use_output_gate:
                expected_linears.add("self_attn.gate")
        else:
            expected_linears = {
                "self_attn.q",
                "self_attn.k",
                "self_attn.v",
                "self_attn.out",
                "mlp.gate",
                "mlp.up",
                "mlp.down",
            }
            if config.use_output_gate:
                expected_linears.add("self_attn.gate")
        assert actual_linears == expected_linears
        assert expected_linears <= declared
        assert declared - actual_linears <= {"self_attn.gate"}

        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, (case, key)
            if owner in actual_linears:
                assert spec.quantize, (case, owner)
                assert owner in declared, (case, owner)
            else:
                assert not spec.quantize, (case, owner)
                assert "!" in spec.flags, (case, owner)

        assert plan.find("self_attn.q.undeclared") is None
        assert plan.find("self_attn.undeclared") is None
        assert MiniCPMSALAQModel.awq_fold_declarations(wrapper, layer) == []
        assert wrapper.awq_get_modules_for_scaling(layer, {}, {}) == []


def test_module_plan_canonical_roles_and_exclusions():
    plan = ModulePlan.from_tree(MiniCPMSALAQModel.module_tree)
    assert plan.find("self_attn.q").roles == ("q",)
    assert plan.find("self_attn.k").roles == ("k",)
    assert plan.find("self_attn.v").roles == ("v",)
    assert plan.find("self_attn.out").roles == ("o",)
    assert plan.find("self_attn.gate").roles == ("gate",)
    assert plan.find("self_attn.q_extra") is None
    assert plan.find("self_attn.extra") is None
    assert plan.find("mlp.extra") is None
    for excluded in (
        "self_attn.q_norm",
        "self_attn.k_norm",
        "self_attn.o_norm",
        "input_layernorm",
        "post_attention_layernorm",
    ):
        spec = plan.find(excluded)
        assert spec is not None and not spec.quantize and "!" in spec.flags
