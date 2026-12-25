# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.gigachat4 import GigaChat4QModel
from gptqmodel.models.ports.gigachat4 import GigaChat4Config, GigaChat4ForCausalLM
from tests.test_gigachat4_local_port import tiny_model, tiny_values


def test_model_registry_and_fusion_policy():
    assert MODEL_MAP["gigachat4"] is GigaChat4QModel
    assert GigaChat4QModel.fusable is None
    assert GigaChat4QModel.fp8_modules_from_checkpoint is True
    assert GigaChat4QModel.dynamic_expert_index == "n_routed_experts"
    assert GigaChat4QModel.pre_lm_head_norm_module == "model.norm"
    assert GigaChat4QModel.rotary_embedding == "model.rotary_emb"
    assert GigaChat4QModel.loader.config_class.endswith("GigaChat4Config")
    assert GigaChat4QModel.loader.model_class.endswith("GigaChat4ForCausalLM")


@pytest.mark.parametrize("device", ["cpu", "meta"])
@pytest.mark.parametrize(
    "q_lora_rank,norm_type,indexer_norm_type,gating,use_shared_sigmoid,gated_attention",
    [
        (
            16,
            "ZeroCenteredGatedNorm",
            "LlamaRMSNorm",
            "gated_rmsnorm_sigmoid_zero_centered",
            False,
            True,
        ),
        (
            None,
            "GatedNorm",
            "GatedNorm",
            "gated_rmsnorm_sigmoid",
            True,
            True,
        ),
        (
            16,
            "ZeroCenteredRMSNorm",
            "ZeroCenteredGatedNorm",
            "gated_rmsnorm",
            False,
            False,
        ),
        (
            None,
            "LlamaRMSNorm",
            "LlamaRMSNorm",
            "sigmoid_gate",
            True,
            True,
        ),
    ],
)
def test_all_live_weight_owners_have_exact_plan_tags(
    device,
    q_lora_rank,
    norm_type,
    indexer_norm_type,
    gating,
    use_shared_sigmoid,
    gated_attention,
):
    config = GigaChat4Config(
        **tiny_values(
            q_lora_rank=q_lora_rank,
            norm_type=norm_type,
            indexer_norm_type=indexer_norm_type,
            linear_gating_type=gating,
            use_shared_expert_sigmoid=use_shared_sigmoid,
            gated_attention=gated_attention,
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
            owner = (
                key.rsplit(".", 1)[0]
                if key.endswith((".weight", ".bias"))
                else key
            )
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
        assert layer.layer_type == (
            "full_attention" if index == 1 else "linear_attention"
        )
        assert wrapper.awq_fold_declarations(layer) == []


def test_out_of_model_tensors_cover_configured_draft_depth():
    config = GigaChat4Config(**tiny_values(num_nextn_predict_layers=2))
    with torch.device("meta"):
        model = GigaChat4ForCausalLM(config)
    wrapper = GigaChat4QModel(model=model, quantized=False, quantize_config=None)
    assert wrapper.out_of_model_tensors == {
        "prefixes": ["model.layers.2", "model.layers.3"]
    }
    tiny = tiny_model()
    wrapper = GigaChat4QModel(model=tiny, quantized=False, quantize_config=None)
    assert wrapper.out_of_model_tensors is None


def test_plan_rejects_undeclared_norm_attention_indexer_and_router_descendants():
    model = tiny_model(first_k_dense_replace=1)
    plan = GigaChat4QModel(
        model=model, quantized=False, quantize_config=None
    ).module_plan()
    for layer in model.model.layers:
        assert plan.find("input_layernorm.unknown") is None
        assert plan.find("self_attn.unknown") is None
        assert plan.find("self_attn.indexer.unknown") is None
        assert plan.find("mlp.router.unknown") is None


def test_released_fixture_config_module_plan_covers_all_live_weights():
    fixtures = (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "cleanroom"
        / "gigachat4"
    )
    for layout in ("hybrid", "dense"):
        raw = json.loads((fixtures / layout / "config.json").read_text())
        config = GigaChat4Config.from_dict(raw)
        with torch.device("meta"):
            model = GigaChat4ForCausalLM(config)
        wrapper = GigaChat4QModel(
            model=model, quantized=False, quantize_config=None
        )
        plan = wrapper.module_plan()
        quantized = 0
        for index, layer in enumerate(model.model.layers):
            for key in layer.state_dict():
                owner = (
                    key.rsplit(".", 1)[0]
                    if key.endswith((".weight", ".bias"))
                    else key
                )
                spec = plan.find(owner)
                assert spec is not None, (layout, index, key, owner)
                assert not spec.capture_only, (layout, index, key, owner)
                if spec.quantize:
                    quantized += 1
                    continue
                assert (
                    "gate_up_projection" in owner
                    or "gate_down_projection" in owner
                    or "indexer." in owner
                    or owner.endswith(
                        (
                            "input_layernorm",
                            "post_attention_layernorm",
                            "post_self_attn_layernorm",
                            "post_feedforward_layernorm",
                            "self_attn.q_a_layernorm",
                            "self_attn.kv_a_layernorm",
                            "self_attn.gate",
                            "self_attn.norm",
                            "self_attn.conv1d",
                            "self_attn.in_proj_ba",
                            "self_attn.A_log",
                            "self_attn.dt_bias",
                            "mlp.router",
                            "mlp.router.e_score_correction_bias",
                        )
                    )
                ), (layout, index, owner)
        assert quantized == 31, (layout, quantized)
        assert wrapper.out_of_model_tensors is None


def test_definition_declares_lazy_aliases_for_indexer_and_draft_head():
    aliases = GigaChat4QModel.lazy_checkpoint_aliases
    assert (r"\.indexer\.q\.", ".indexer.wq_b.") in aliases
    assert (r"\.indexer\.k\.", ".indexer.wk.") in aliases
    assert (r"\.shared_head\.lm_head\.", ".shared_head.head.") in aliases
    assert (r"^shared_head\.lm_head\.", "shared_head.head.") in aliases


@pytest.mark.parametrize("layernorm_type", ["pre", "post", "pre_post"])
def test_layernorm_modes_plan_covers_live_weights(layernorm_type):
    config = GigaChat4Config(
        **tiny_values(layernorm_type=layernorm_type)
    )
    with torch.device("meta"):
        model = GigaChat4ForCausalLM(config)
    wrapper = GigaChat4QModel(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()
    for layer in model.model.layers:
        for key in layer.state_dict():
            owner = (
                key.rsplit(".", 1)[0]
                if key.endswith((".weight", ".bias"))
                else key
            )
            spec = plan.find(owner)
            assert spec is not None, (layernorm_type, key, owner)
            assert not spec.capture_only, (layernorm_type, owner, spec)
            if "layernorm" in owner:
                assert not spec.quantize, (layernorm_type, owner, spec)
