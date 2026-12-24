# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.gigachat35 import GigaChat35QModel
from gptqmodel.models.ports.gigachat35 import GigaChat35Config, GigaChat35ForCausalLM
from tests.test_gigachat35_local_port import tiny_model, tiny_values


def test_model_registry_and_fusion_policy():
    assert MODEL_MAP["gigachat3_5"] is GigaChat35QModel
    assert GigaChat35QModel.fusable is None
    assert GigaChat35QModel.dynamic_expert_index == "n_routed_experts"
    assert GigaChat35QModel.pre_lm_head_norm_module == "model.norm"
    assert GigaChat35QModel.rotary_embedding == "model.rotary_emb"
    assert GigaChat35QModel.loader.config_class.endswith("GigaChat35Config")
    assert GigaChat35QModel.loader.model_class.endswith("GigaChat35ForCausalLM")


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize(
    "q_lora_rank,norm_type,gating,use_shared_sigmoid",
    [
        (16, "ZeroCenteredGatedNorm", "gated_rmsnorm_sigmoid_zero_centered", False),
        (None, "GatedNorm", "gated_rmsnorm_sigmoid", True),
        (16, "ZeroCenteredRMSNorm", "gated_rmsnorm", False),
        (None, "LlamaRMSNorm", "sigmoid_gate", True),
    ],
)
def test_all_live_weight_owners_have_exact_plan_tags(
    device, q_lora_rank, norm_type, gating, use_shared_sigmoid
):
    config = GigaChat35Config(
        **tiny_values(
            q_lora_rank=q_lora_rank,
            norm_type=norm_type,
            linear_gating_type=gating,
            use_shared_expert_sigmoid=use_shared_sigmoid,
            layernorm_type="pre_post",
        )
    )
    with torch.device(device):
        model = GigaChat35ForCausalLM(config)
    wrapper = GigaChat35QModel(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    quantized_attention = {
        "q",
        "q_a_proj",
        "q_b_proj",
        "kv_a_proj_with_mqa",
        "kv_b_proj",
        "gate",
        "out",
        "in_proj_qkvz",
    }
    for index, layer in enumerate(model.model.layers):
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0] if key.endswith((".weight", ".bias")) else key
            spec = plan.find(owner)
            assert spec is not None, (index, key, owner)
            assert not spec.capture_only
            if owner.startswith("self_attn."):
                leaf = owner.split(".")[1]
                assert spec.quantize == (leaf in quantized_attention), (owner, spec)
            elif owner.startswith("mlp."):
                if ".router" in owner or "shared_expert_sigmoid" in owner:
                    assert not spec.quantize, (owner, spec)
                else:
                    assert spec.quantize, (owner, spec)
            else:
                assert not spec.quantize, (owner, spec)
            assert plan.find(owner + ".foreign") is None
        assert layer.layer_type == ("full_attention" if index in (1, 3) else "linear_attention")
        assert wrapper.awq_fold_declarations(layer) == []


def test_out_of_model_tensors_cover_mtp_only_and_tiny_config_has_none():
    config = GigaChat35Config(**tiny_values(num_nextn_predict_layers=2))
    with torch.device("meta"):
        model = GigaChat35ForCausalLM(config)
    wrapper = GigaChat35QModel(model=model, quantized=False, quantize_config=None)
    assert wrapper.out_of_model_tensors == {
        "prefixes": ["model.layers.4", "model.layers.5"]
    }
    tiny = tiny_model()
    wrapper = GigaChat35QModel(model=tiny, quantized=False, quantize_config=None)
    assert wrapper.out_of_model_tensors is None


def test_plan_rejects_undeclared_norm_and_attention_descendants():
    model = tiny_model(first_k_dense_replace=1)
    plan = GigaChat35QModel(model=model, quantized=False, quantize_config=None).module_plan()
    for layer in model.model.layers:
        assert plan.find("input_layernorm.unknown") is None
        assert plan.find("self_attn.unknown") is None
        assert plan.find("mlp.router.unknown") is None


def test_released_config_module_plan_covers_live_weights_and_excludes_mtp():
    from pathlib import Path

    from gptqmodel.models.ports.gigachat35 import GigaChat35Config, GigaChat35ForCausalLM
    from tests.port_assets import read_port_json

    fixtures = Path(__file__).resolve().parents[2] / "gptqmodel/models/ports/gigachat35/fixtures"
    config = GigaChat35Config.from_dict(read_port_json(fixtures / "released_config.json"))
    with torch.device("meta"):
        model = GigaChat35ForCausalLM(config)
    wrapper = GigaChat35QModel(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    quantized = 0
    for index, layer in enumerate(model.model.layers):
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0] if key.endswith((".weight", ".bias")) else key
            spec = plan.find(owner)
            assert spec is not None, (index, key, owner)
            assert not spec.capture_only, (index, key, owner)
            if spec.quantize:
                quantized += 1
                continue
            assert (
                "gate_up_projection" in owner
                or "gate_down_projection" in owner
                or owner.endswith(
                    (
                        "input_layernorm",
                        "post_attention_layernorm",
                        "post_self_attn_layernorm",
                        "post_feedforward_layernorm",
                        "self_attn.q_a_layernorm",
                        "self_attn.kv_a_layernorm",
                        "self_attn.norm",
                        "self_attn.conv1d",
                        "self_attn.in_proj_ba",
                        "self_attn.A_log",
                        "self_attn.dt_bias",
                        "mlp.router",
                        "mlp.router.e_score_correction_bias",
                    )
                )
            ), (index, owner)
    assert quantized == 28656
    assert wrapper.out_of_model_tensors == {
        "prefixes": ["model.layers.40", "model.layers.41"]
    }
