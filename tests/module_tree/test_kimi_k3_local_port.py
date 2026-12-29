# Copyright 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Real decoder checkpoint ownership for K3 and the AttnRes text alias."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from test_kimi_k3_local_port import tiny_config, tiny_k3

from gptqmodel.models.definitions.kimi_k3 import KimiK3QModel, KimiLinearQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.kimi_k3.modeling_kimi_k3 import KimiK3ForConditionalGeneration
from gptqmodel.models.ports.kimi_k3.modeling_kimi_linear import KimiLinearForCausalLM
from gptqmodel.quantization import QuantizeConfig
from gptqmodel.quantization.config import AWQConfig


# sha256 of the canonical layers/blocks plan of both aliases; the live owner test below checks semantics.
PLAN_SHA256 = "d296bf033906357b418ab32acaac9128b12323b671127e8b51d81827fa47b340"


def test_port_registry_plan_is_pinned_for_both_aliases():
    plan = {
        definition.__name__: {
            "layers": definition.extract_layers_node(),
            "blocks": definition.build_layer_modules(definition.module_tree, include_capture_only=True),
        }
        for definition in (KimiK3QModel, KimiLinearQModel)
    }
    assert hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest() == PLAN_SHA256


def test_routed_expert_checkpoint_leaves_map_to_canonical_roles():
    prefix = "language_model.model.layers.1.block_sparse_moe.experts.7"
    runtime_prefix = "language_model.model.layers.1.mlp.experts.7"
    for released, canonical in (("w1", "gate"), ("w3", "up"), ("w2", "down")):
        key = f"{prefix}.{released}.weight"
        runtime = f"{runtime_prefix}.{canonical}.weight"
        assert KimiK3QModel.checkpoint_key_for_load(key) == runtime
        assert KimiK3QModel.checkpoint_key_for_save(runtime) == key

    for released, runtime in (
        (
            "language_model.model.layers.0.mlp.gate.weight",
            "language_model.model.layers.0.mlp.gate.weight",
        ),
        (
            "language_model.model.layers.0.mlp.up.weight",
            "language_model.model.layers.0.mlp.up.weight",
        ),
        (
            "language_model.model.layers.1.block_sparse_moe.gate.weight",
            "language_model.model.layers.1.mlp.router.weight",
        ),
        (
            "language_model.model.layers.1.block_sparse_moe.shared_experts.up.weight",
            "language_model.model.layers.1.mlp.shared_experts.up.weight",
        ),
        (
            "language_model.model.layers.3.block_sparse_moe.routed_expert_up_proj.weight",
            "language_model.model.layers.3.mlp.routed_expert_up_proj.weight",
        ),
        (
            "language_model.model.layers.3.block_sparse_moe.gate.weight",
            "language_model.model.layers.3.mlp.router.weight",
        ),
    ):
        assert KimiK3QModel.checkpoint_key_for_load(released) == runtime
        assert KimiK3QModel.checkpoint_key_for_save(runtime) == released


@pytest.mark.parametrize("mode", ["mla", "hybrid", "kda"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_live_checkpoint_owners_and_routed_expert_tags(mode, nested, device):
    config = tiny_k3(mode=mode) if nested else tiny_config(mode)
    definition = KimiK3QModel if nested else KimiLinearQModel
    with torch.device(device):
        model = (KimiK3ForConditionalGeneration if nested else KimiLinearForCausalLM)(config).eval()
    decoder = model.language_model.model if nested else model.model
    plan = ModulePlan.from_tree(definition.module_tree)
    routed = {f"mlp.experts.{i}.{projection}" for i in range(4) for projection in ("gate", "up", "down")}
    qnames = {name for group in definition.simple_layer_modules(config, QuantizeConfig()) for name in group}
    assert qnames == routed
    assert plan.find("mlp.experts.1.gate.undeclared") is None
    for index, layer in enumerate(decoder.layers):
        expected = {
            f"{name}.weight"
            for name in (
                "input_layernorm",
                "post_attn_layernorm",
                "self_attn_res_norm",
                "self_attn_res_proj",
                "mlp_res_norm",
                "mlp_res_proj",
            )
        }
        if layer.is_linear_attn:
            names = (
                "q",
                "k",
                "v",
                "b_proj",
                "f_a_proj",
                "f_b_proj",
                "g_proj",
                "out",
                "q_conv1d",
                "k_conv1d",
                "v_conv1d",
                "o_norm",
            )
            expected |= {"self_attn.A_log", "self_attn.dt_bias"}
        else:
            names = (
                "q_a_proj",
                "q_a_layernorm",
                "q_b_proj",
                "kv_a_proj_with_mqa",
                "kv_a_layernorm",
                "kv_b_proj",
                "out",
                "g_proj",
            )
        expected |= {f"self_attn.{name}.weight" for name in names}
        if index == 0:
            expected |= {f"mlp.{projection}.weight" for projection in ("gate", "up", "down")}
        else:
            expected |= {name + ".weight" for name in routed}
            expected |= {
                f"mlp.{name}.weight"
                for name in (
                    "router",
                    "routed_expert_down_proj",
                    "routed_expert_up_proj",
                    "routed_expert_norm",
                    "shared_experts.gate",
                    "shared_experts.up",
                    "shared_experts.down",
                )
            }
            expected.add("mlp.router.e_score_correction_bias")
            expert = layer.mlp.experts[0]
            assert expert.gate.weight.shape == (12, 8) and expert.down.weight.shape == (8, 12)
        assert set(layer.state_dict()) == expected
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0]
            assert layer.get_submodule(owner) is not None
            spec = plan.find(owner)
            assert spec is not None, (index, key)
            assert spec.quantize == (owner in routed)
            if not spec.quantize:
                assert "!" in spec.flags
            else:
                assert spec.roles == (owner.rsplit(".", 1)[-1],)
    prefix = "language_model." if nested else ""
    allowed = {
        prefix + name
        for name in (
            "model.token_embedding.weight",
            "model.norm.weight",
            "model.output_attn_res_norm.weight",
            "model.output_attn_res_proj.weight",
            "lm_head.weight",
        )
    }
    external = {key for key in model.state_dict() if not key.startswith(prefix + "model.layers.")}
    if nested:
        assert any(key.startswith("vision_tower.") for key in external)
        assert any(key.startswith("mm_projector.") for key in external)
        external = {key for key in external if not key.startswith(("vision_tower.", "mm_projector."))}
    assert external == allowed


@pytest.mark.parametrize("nested", [False, True])
def test_awq_rejected_before_capture_or_weight_mutation(nested):
    definition = KimiK3QModel if nested else KimiLinearQModel
    model = KimiLinearForCausalLM(tiny_config()).eval()
    before = {key: value.clone() for key, value in model.state_dict().items()}
    for quantize_config in (QuantizeConfig(), AWQConfig()):
        wrapper = SimpleNamespace(model=model, quantize_config=quantize_config)
        with pytest.raises(NotImplementedError, match="prefix_sum and block_residual"):
            definition.quantize(wrapper, object())
    with pytest.raises(NotImplementedError, match="AWQ is unqualified"):
        definition.awq_get_modules_for_scaling(SimpleNamespace(), model.model.layers[1], {}, {})
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)


@pytest.mark.parametrize("suffix", ["norm", "proj"])
def test_kimi_residual_checkpoint_names(suffix):
    from gptqmodel_torch.kimi_linear import _rename_key

    prefix = "language_model.model.layers.1."
    released = f"{prefix}self_attention_res_{suffix}.weight"
    runtime = f"{prefix}self_attn_res_{suffix}.weight"
    assert KimiK3QModel.checkpoint_key_for_load(released) == runtime
    assert KimiK3QModel.checkpoint_key_for_save(runtime) == released
    assert _rename_key(released) == runtime
    assert _rename_key(runtime) == runtime
