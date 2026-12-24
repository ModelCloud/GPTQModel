# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.mistral_large4 import MistralLarge4QModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.mistral_large4 import (
    MistralLarge4Config,
    MistralLarge4ForConditionalGeneration,
)
from gptqmodel.models.ports.runtime.checkpoint_io import revert_weight_conversion
from tests.test_mistral_large4_local_port import tiny_values


FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "fixtures/ports/mistral_large4/released_config.json"
)


def _assert_layer_ownership(model, config):
    plan = ModulePlan.from_tree(MistralLarge4QModel.module_tree)
    for layer_idx, layer in enumerate(model.model.language_model.layers):
        expected = (
            {
                "self_attn.q",
                "self_attn.out",
                "mlp.gate",
                "mlp.up",
                "mlp.down",
            }
            if layer_idx == 0
            else {
                "self_attn.q",
                "self_attn.out",
                "mlp.experts",
                "mlp.shared_experts.gate",
                "mlp.shared_experts.up",
                "mlp.shared_experts.down",
            }
        )
        actual = {
            owner
            for owner in {
                name.rsplit(".", 1)[0] for name in layer.state_dict()
            }
            if plan.find(owner).quantize
        }
        assert actual == expected, (layer_idx, actual, expected)
        for name in layer.state_dict():
            owner = name.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, (layer_idx, owner)
            assert spec.quantize == (owner in expected), (layer_idx, owner)
            if owner.startswith(
                (
                    "input_layernorm",
                    "post_attention_layernorm",
                    "self_attn.kv_a",
                    "self_attn.kv_b",
                    "self_attn.softmax_scaling",
                    "self_attn.indexer",
                    "mlp.router",
                )
            ):
                assert not spec.quantize, owner
    return plan


def test_released_meta_model_is_fully_owned_by_the_module_plan():
    config = MistralLarge4Config.from_pretrained(FIXTURE)
    with torch.device("meta"):
        model = MistralLarge4ForConditionalGeneration(config)
    plan = _assert_layer_ownership(model, config.text_config)
    assert plan.specs
    # Names in the pinned publisher index, excluding qscale companions and MTP.
    released_keys = revert_weight_conversion(model, model.state_dict())
    assert len(released_keys) == 28857
    assert sha256("\n".join(sorted(released_keys)).encode()).hexdigest() == (
        "a98bbd7313da5d56e1ca801d26ddd01d5ed31b8b0ee81be9964a5b7b2dcd5c60"
    )
    assert MODEL_MAP["mistral_large4"] is MistralLarge4QModel
    assert MistralLarge4QModel.fusable is None
    assert MistralLarge4QModel.pre_lm_head_norm_module == "model.language_model.norm"
    assert MistralLarge4QModel.rotary_embedding == "model.language_model.rotary_emb"
    assert MistralLarge4QModel.out_of_model_tensors == {"prefixes": ["mtp_dspark"]}


def test_tiny_shared_layers_keep_only_their_own_state_and_quantize_selected_modules():
    config = MistralLarge4Config(**tiny_values())
    with torch.device("meta"):
        model = MistralLarge4ForConditionalGeneration(config)
    _assert_layer_ownership(model, config.text_config)
    text_query = model.model.language_model.layers[0].self_attn.q
    vision_query = model.model.vision_tower.layers[0].self_attn.q
    assert (text_query.node_name, text_query.node_path) == ("q", ".text.layer.0.attention.q")
    assert (vision_query.node_name, vision_query.node_path) == ("q", ".vision.layer.0.attention.q")
    declared = {
        name
        for block in MistralLarge4QModel.simple_layer_modules(
            config.text_config, SimpleNamespace(dynamic=None)
        )
        for name in block
    }
    expected_declared = {
        "self_attn.q",
        "self_attn.out",
        "mlp.gate",
        "mlp.up",
        "mlp.down",
        "mlp.shared_experts.gate",
        "mlp.shared_experts.up",
        "mlp.shared_experts.down",
    }
    for expert_idx in range(config.text_config.n_routed_experts):
        expected_declared.update(
            {
                f"mlp.experts.{expert_idx}.gate",
                f"mlp.experts.{expert_idx}.up",
                f"mlp.experts.{expert_idx}.down",
            }
        )
    assert declared == expected_declared
    assert not any(
        marker in name
        for name in declared
        for marker in ("router", "indexer", "kv_a", "kv_b", "softmax")
    )

    shared_kv = model.model.language_model.layers[2]
    assert "kv_a_proj_with_mqa.weight" not in shared_kv.self_attn.state_dict()
    assert "kv_a_layernorm.weight" not in shared_kv.self_attn.state_dict()
    assert shared_kv.self_attn.indexer is not None
    shared_indexer = model.model.language_model.layers[3]
    assert "kv_a_proj_with_mqa.weight" not in shared_indexer.self_attn.state_dict()
    assert shared_indexer.self_attn.indexer is None

    dense = model.model.language_model.layers[0]
    assert "router.weight" not in dense.mlp.state_dict()
    assert "experts.gate_up_proj" not in dense.mlp.state_dict()

    sparse = model.model.language_model.layers[1]
    assert "router.weight" in sparse.mlp.state_dict()
    assert "experts.gate_up_proj" in sparse.mlp.state_dict()
    assert "experts.down_proj" in sparse.mlp.state_dict()
    assert "shared_experts.gate.weight" in sparse.mlp.state_dict()


def test_checkpoint_key_mapping_is_bijective_for_released_layout():
    config = MistralLarge4Config.from_pretrained(FIXTURE)
    with torch.device("meta"):
        model = MistralLarge4ForConditionalGeneration(config)
    mapping = MistralLarge4QModel.resolve_hf_conversion_map_reversed(model)
    from gptqmodel.weight_loader.translate import CheckpointTranslator

    translator = CheckpointTranslator(
        session=SimpleNamespace(weight_map={}),
        config=config,
        hf_conversion_map_reversed=mapping,
        target_model=model,
    )

    def candidates(runtime_name):
        return translator._all_runtime_to_checkpoint_candidates(runtime_name)

    assert "tok_embeddings.weight" in candidates("model.language_model.token_embedding.weight")
    assert "lerope.alpha" in candidates("model.language_model.rotary_emb.alpha")
    assert "layers.0.attention.wq.weight" in candidates(
        "model.language_model.layers.0.self_attn.q.weight"
    )
    assert "vision_encoder.transformer.layers.0.attention.wk.weight" in candidates(
        "model.vision_tower.layers.0.self_attn.k.weight"
    )
    assert "vision_language_adapter.w_out.weight" in candidates(
        "model.multi_modal_projector.linear_2.weight"
    )
    representative = (
        "model.language_model.token_embedding.weight",
        "model.language_model.rotary_emb.alpha",
        "model.language_model.layers.0.self_attn.q.weight",
        "model.vision_tower.layers.0.self_attn.k.weight",
        "model.multi_modal_projector.linear_2.weight",
    )
    assert all(
        "$" not in name
        for runtime_name in representative
        for name in candidates(runtime_name)
    )
