# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Kimi-VL module-plan, checkpoint boundary and qualification contracts."""

from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.kimi_vl import KimiVLQModel
from gptqmodel.models.fusable import require_fusable_config
from gptqmodel.models.local import LocalModelLoader
from gptqmodel.models.ports.kimi_vl.checkpoint import (
    checkpoint_key_for_load,
    checkpoint_key_for_save,
    is_derived_rope_key,
    normalize_checkpoint_index,
)
from gptqmodel.models.ports.kimi_vl.configuration_kimi_vl import KimiVLConfig


ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "cleanroom" / "kimi_vl"

EXPECTED_BLOCKS = [
    ["input_layernorm:!"],
    ["self_attn.q", "self_attn.kv_a_proj_with_mqa", "self_attn.kv_a_layernorm:!"],
    ["self_attn.kv_b_proj"],
    ["self_attn.out"],
    ["post_attention_layernorm:!"],
    ["mlp.gate", "mlp.up"],
    ["mlp.down"],
    ["mlp.router:!", "mlp.router.e_score_correction_bias:!"],
    ["mlp.experts.{expert_index}.gate", "mlp.experts.{expert_index}.up"],
    ["mlp.experts.{expert_index}.down"],
    ["mlp.shared_experts.gate", "mlp.shared_experts.up"],
    ["mlp.shared_experts.down"],
]


def _tiny_model():
    config = KimiVLConfig.from_pretrained(str(FIXTURE_DIR))
    return config, KimiVLQModel.loader.from_config(config)


def test_kimi_vl_plan_expert_expansion_and_fusion_rejection():
    definition = MODEL_MAP["kimi_vl"]
    assert definition is KimiVLQModel
    assert definition.extract_layers_node() == ["language_model.model.layers"]
    assert definition.build_layer_modules(definition.module_tree, include_capture_only=True) == EXPECTED_BLOCKS
    assert definition.fusable is None
    assert definition.dynamic_expert_index == "n_routed_experts"
    assert definition.support_batch_quantize is False
    assert definition.layer_modules_strict is False
    assert definition.awq_groups_from_tree_order is True
    assert definition.require_load_processor is False
    assert definition.require_load_tokenizer is False

    with pytest.raises(ValueError):
        require_fusable_config(definition, "kimi_vl")

    config, _ = _tiny_model()
    expanded = definition.build_moe_modules_if_need(
        config,
        definition.build_layer_modules(definition.module_tree, include_capture_only=True),
    )
    expanded_names = {entry.split(":", 1)[0] for block in expanded for entry in block}
    assert not any("{expert_index}" in name for name in expanded_names)
    assert {
        f"mlp.experts.{expert}.{projection}"
        for expert in range(config.text_config.experts)
        for projection in ("gate", "up", "down")
    } <= expanded_names


def test_kimi_vl_live_plan_owns_quantizable_linears_only():
    config, model = _tiny_model()
    wrapper = KimiVLQModel(
        model=model,
        quantized=False,
        quantize_config=None,
        tokenizer=None,
        model_local_path=str(FIXTURE_DIR),
    )
    plan = wrapper.module_plan()

    assert wrapper.extract_layers_node() == ["language_model.model.layers"]
    assert wrapper.pre_lm_head_norm_module == "language_model.model.norm"
    assert wrapper.get_base_modules(model) == [
        "language_model.lm_head",
        "language_model.model.token_embedding",
        "language_model.model.norm",
        "vision_tower",
        "multi_modal_projector",
    ]
    assert wrapper.multimodal_core_required == ("vision_tower", "multi_modal_projector")
    assert wrapper.calibration_vision_module == "vision_tower"
    assert wrapper.calibration_vision_input_keys == ("pixel_values", "image_grid_hws")

    attention = {"self_attn.q", "self_attn.kv_a_proj_with_mqa", "self_attn.kv_b_proj", "self_attn.out"}
    dense = {"mlp.gate", "mlp.up", "mlp.down"}
    experts = {
        f"mlp.experts.{expert}.{projection}"
        for expert in range(config.text_config.experts)
        for projection in ("gate", "up", "down")
    }
    shared = {"mlp.shared_experts.gate", "mlp.shared_experts.up", "mlp.shared_experts.down"}

    for index, layer in enumerate(model.language_model.model.layers):
        expected = attention | (dense if index == 0 else experts | shared)
        found = set()
        for name, module in layer.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            spec = plan.find(name)
            assert spec is not None, f"layer {index}: unowned linear {name}"
            assert spec.quantize, f"layer {index}: non-quantized linear {name}"
            found.add(name)
        assert found == expected

    for excluded in (
        "input_layernorm",
        "post_attention_layernorm",
        "self_attn.kv_a_layernorm",
        "mlp.router",
        "mlp.router.e_score_correction_bias",
    ):
        spec = plan.find(excluded)
        assert spec is not None, excluded
        assert not spec.quantize, excluded
    assert plan.find("self_attn.q_suffix") is None
    assert plan.roles("self_attn.q") == ("q",)
    assert plan.roles("self_attn.kv_b_proj") == ("k", "v")
    assert plan.roles("self_attn.out") == ("o",)
    assert plan.roles("mlp.experts.3.gate") == ("gate",)
    assert plan.roles("mlp.shared_experts.up") == ("up",)
    assert plan.expert_containers() == ("mlp.experts",)
    assert plan.shared_expert_containers() == ("mlp.shared_experts",)

    with pytest.raises(NotImplementedError, match="AWQ scale search"):
        wrapper.awq_get_modules_for_scaling(None, {}, {})


def test_kimi_vl_released_checkpoint_mapping_and_derived_rope():
    _, model = _tiny_model()
    released = load_file(FIXTURE_DIR / "weights.safetensors")
    runtime = {checkpoint_key_for_load(name) for name in released}
    assert set(model.state_dict()) == runtime

    for released_name in released:
        canonical = checkpoint_key_for_load(released_name)
        assert checkpoint_key_for_save(canonical) == released_name
        assert KimiVLQModel.checkpoint_key_for_load(released_name) == canonical
        assert KimiVLQModel.checkpoint_key_for_save(canonical) == released_name

    derived = "language_model.model.layers.0.self_attn.rotary_emb.inv_freq"
    retained = "language_model.model.layers.0.self_attn.q.weight"
    assert is_derived_rope_key(derived)
    assert not is_derived_rope_key(retained)
    assert normalize_checkpoint_index({derived: 1, retained: 2}) == {retained: 2}
    assert KimiVLQModel.normalize_checkpoint_index({derived: 1, retained: 2}) == {retained: 2}


def test_kimi_vl_loader_registration_and_documentation():
    loader = KimiVLQModel.loader
    assert isinstance(loader, LocalModelLoader)
    assert loader.config_class.endswith(".configuration_kimi_vl.KimiVLConfig")
    assert loader.model_class.endswith(".modeling_kimi_vl.KimiVLForConditionalGeneration")
    assert loader.processor_class.endswith(".processing_kimi_vl.KimiVLProcessor")
    assert loader.tokenizer_class.endswith(".tokenization_kimi_vl.KimiVLTokenizer")
    assert loader.checkpoint_key_for_load is not None
    assert KimiVLQModel.require_trust_remote_code is False

    notice = (ROOT / "gptqmodel/models/ports/kimi_vl/NOTICE").read_text()
    for revision in (
        "398eede0903cd983a2bfa0cc634e9ac1d843f375",
        "f49b28caecaa62d8ada68f639d06aad8b2aea7b6",
        "0a8fb6e9e92593514e014dbf50c7cbefd5bf813f",
        "da2234b05b63997a8678f0888546aa439cd0eb1a",
        "ba2d8c384ae8381aaa4b5e92c275582935612ef9",
    ):
        assert revision in notice
    assert "Transformers 4.50.3" in notice
