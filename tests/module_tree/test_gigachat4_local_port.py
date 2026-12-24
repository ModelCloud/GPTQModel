# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.gigachat4 import GigaChat4QModel
from gptqmodel.models.ports.gigachat4 import GigaChat4Config, GigaChat4ForCausalLM
from tests.test_gigachat4_local_port import (
    expected_tiny_quantized_paths,
    tiny_model,
    tiny_values,
)


def test_model_registry_and_fusion_policy():
    assert MODEL_MAP["gigachat4"] is GigaChat4QModel
    assert GigaChat4QModel.fusable is None
    assert GigaChat4QModel.dynamic_expert_index == "n_routed_experts"
    assert GigaChat4QModel.pre_lm_head_norm_module == "model.norm"
    assert GigaChat4QModel.rotary_embedding == "model.rotary_emb"
    assert GigaChat4QModel.loader.config_class.endswith("GigaChat4Config")
    assert GigaChat4QModel.loader.model_class.endswith("GigaChat4ForCausalLM")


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
    config = GigaChat4Config(
        **tiny_values(
            q_lora_rank=q_lora_rank,
            norm_type=norm_type,
            linear_gating_type=gating,
            use_shared_expert_sigmoid=use_shared_sigmoid,
            layernorm_type="pre_post",
        )
    )
    with torch.device(device):
        model = GigaChat4ForCausalLM(config)
    wrapper = GigaChat4QModel(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    quantized_attention = {
        "q",
        "q_a_proj",
        "q_b_proj",
        "kv_a_proj_with_mqa",
        "kv_b_proj",
        "out",
        "in_proj_qkvz",
    }
    for index, layer in enumerate(model.model.layers):
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0] if key.endswith((".weight", ".bias")) else key
            spec = plan.find(owner)
            assert spec is not None, (index, key, owner)
            assert not spec.capture_only
            if owner.startswith("self_attn.indexer."):
                assert not spec.quantize, (owner, spec)
            elif owner.startswith("self_attn."):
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
    config = GigaChat4Config(**tiny_values(num_nextn_predict_layers=2))
    with torch.device("meta"):
        model = GigaChat4ForCausalLM(config)
    wrapper = GigaChat4QModel(model=model, quantized=False, quantize_config=None)
    assert wrapper.out_of_model_tensors == {
        "prefixes": ["model.layers.4", "model.layers.5"]
    }
    tiny = tiny_model()
    wrapper = GigaChat4QModel(model=tiny, quantized=False, quantize_config=None)
    assert wrapper.out_of_model_tensors is None


def test_plan_rejects_undeclared_norm_attention_and_indexer_descendants():
    model = tiny_model(first_k_dense_replace=1)
    plan = GigaChat4QModel(model=model, quantized=False, quantize_config=None).module_plan()
    for layer in model.model.layers:
        assert plan.find("input_layernorm.unknown") is None
        assert plan.find("self_attn.unknown") is None
        assert plan.find("self_attn.indexer.unknown") is None
        assert plan.find("mlp.router.unknown") is None


def test_quantizable_linear_owners_match_explicit_target_set():
    model = tiny_model(first_k_dense_replace=1)
    plan = GigaChat4QModel(
        model=model, quantized=False, quantize_config=None
    ).module_plan()
    expected = expected_tiny_quantized_paths()
    actual = set()
    excluded = set()
    for index, layer in enumerate(model.model.layers):
        for name, module in layer.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            path = f"model.layers.{index}.{name}"
            spec = plan.find(name)
            assert spec is not None, path
            if spec.quantize:
                actual.add(path)
            else:
                excluded.add(path)
    assert len(expected) == 62
    assert actual == expected
    assert excluded
    assert not (actual & excluded)
    assert "model.layers.1.self_attn.indexer.wq_b" in excluded
    assert "model.layers.1.self_attn.indexer.wk" in excluded
    assert "model.layers.1.self_attn.indexer.weights_proj" in excluded
    assert "model.layers.1.self_attn.gate" in excluded
    assert "model.layers.1.mlp.shared_experts.gate" in actual
    assert "model.layers.0.input_layernorm.gate_up_projection" in excluded
