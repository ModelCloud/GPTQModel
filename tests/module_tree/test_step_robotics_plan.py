# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Module-plan, checkpoint-ownership and AWQ-policy checks for Step3-VL-10B."""

from __future__ import annotations

import json
from pathlib import Path

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.step_robotics import StepRoboticsQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.step_robotics import (
    Step3VL10BForCausalLM,
    StepRoboticsConfig,
    StepRoboticsTextConfig,
    StepRoboticsVisionConfig,
)


def _tiny_config() -> StepRoboticsConfig:
    return StepRoboticsConfig(
        text_config=StepRoboticsTextConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            max_position_embeddings=64,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        ),
        vision_config=StepRoboticsVisionConfig(
            width=8,
            layers=1,
            heads=2,
            image_size=8,
            patch_size=4,
        ),
        image_token_id=30,
        projector_bias=False,
    )


def test_registry_and_registered_blocks_match_fixture():
    assert MODEL_MAP["step_robotics"] is StepRoboticsQModel
    fixture = json.loads(
        (Path(__file__).parent / "fixtures/registered_module_plans.json").read_text()
    )
    assert fixture["models"]["step_robotics"] == "StepRoboticsQModel"
    expected = fixture["cases"]["StepRoboticsQModel/gptq"]
    blocks = StepRoboticsQModel.build_layer_modules(
        StepRoboticsQModel.module_tree, include_capture_only=True
    )
    assert blocks == expected["blocks"]


def test_every_decoder_weight_has_an_owner_and_only_linears_are_quantized():
    config = _tiny_config()
    model = Step3VL10BForCausalLM(config).eval()
    _convert_model_with_defuser(
        StepRoboticsQModel, model, cleanup_original=False
    )
    wrapper = StepRoboticsQModel(
        model=model, quantized=False, quantize_config=None
    )
    plan = wrapper.module_plan()
    quantized = {
        name
        for block in wrapper.simple_layer_modules(config.text_config, None)
        for name in block
    }
    assert quantized == {
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.out",
        "mlp.gate",
        "mlp.up",
        "mlp.down",
    }
    assert not any(
        "vision_model" in name
        or "modality_projector" in name
        or "lm_head" in name
        or "token_embedding" in name
        for name in quantized
    )
    assert wrapper.fusable is None
    assert StepRoboticsQModel.awq_groups_from_tree_order is False

    for index, layer in enumerate(model.model.language_model.layers):
        for key in layer.state_dict():
            owner = (
                key.rsplit(".", 1)[0]
                if key.endswith((".weight", ".bias"))
                else key
            )
            spec = plan.find(owner)
            assert spec is not None, (index, key)
            if spec.quantize:
                assert owner in quantized, (index, key)
            else:
                assert set(spec.flags) & {"!", "?"}, (index, key)
        assert wrapper.awq_fold_declarations(layer) == []

    assert (
        model.model.language_model.layers[0].self_attn.q.node_path
        == ".text.layer.0.attention.q"
    )
    vision_qkv = model.model.vision_model.layers[0].self_attn.fused_qkv
    assert vision_qkv.node_name == "fused_qkv"
    assert vision_qkv.node_path == ".vision.layer.0.attention.fused_qkv"


def test_awq_inventory_records_plain_quantization_policy():
    fixture = json.loads(
        (Path(__file__).parent / "fixtures/awq_fold_plans.json").read_text()
    )
    rows = fixture["step_robotics"]["default"]["layers"][
        "model.language_model.layers"
    ]
    assert rows == [{"layers": "0-1", "groups": []}]


def test_checkpoint_adapter_resolves_released_and_canonical_names():
    names = {
        "model.layers.0.self_attn.q_proj.weight": "model.language_model.layers.0.self_attn.q.weight",
        "vision_model.transformer.resblocks.0.attn.in_proj_weight": (
            "model.vision_model.layers.0.self_attn.fused_qkv.weight"
        ),
        "vision_model.vit_downsampler2.bias": "model.vision_model.downsample.1.bias",
        "vit_large_projector.weight": "model.modality_projector.weight",
        "lm_head.weight": "lm_head.weight",
    }
    for released, canonical in names.items():
        assert StepRoboticsQModel.checkpoint_key_for_load(released) == canonical
        assert StepRoboticsQModel.checkpoint_key_for_load(canonical) == canonical
