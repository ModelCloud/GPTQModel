# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Registry, module-plan and ownership checks for dots.ocr."""

from __future__ import annotations

import json
from pathlib import Path

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.dots_ocr import DotsOCRQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.dots_ocr import DotsOCRConfig, DotsOCRForCausalLM


FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "cleanroom" / "dots_ocr"
EXPECTED_BLOCKS = [
    ["input_layernorm:!"],
    ["self_attn.q", "self_attn.k", "self_attn.v"],
    ["self_attn.out"],
    ["post_attention_layernorm:!"],
    ["mlp.gate", "mlp.up"],
    ["mlp.down"],
]


def test_registry_and_registered_blocks_match_fixture():
    assert MODEL_MAP["dots_ocr"] is DotsOCRQModel
    fixture = json.loads(
        (Path(__file__).parent / "fixtures" / "registered_module_plans.json").read_text()
    )
    assert fixture["models"]["dots_ocr"] == "DotsOCRQModel"
    expected = fixture["cases"]["DotsOCRQModel/gptq"]
    assert expected["layers"] == ["model.layers"]
    assert expected["blocks"] == EXPECTED_BLOCKS
    blocks = DotsOCRQModel.build_layer_modules(
        DotsOCRQModel.module_tree, include_capture_only=True
    )
    assert blocks == EXPECTED_BLOCKS


def test_actual_decoder_ownership_quantization_scope_and_node_paths():
    config = DotsOCRConfig.from_pretrained(FIXTURES)
    model = DotsOCRForCausalLM(config).eval()
    _convert_model_with_defuser(DotsOCRQModel, model, cleanup_original=False)
    wrapper = DotsOCRQModel(model=model, quantized=False, quantize_config=None)
    plan = wrapper.module_plan()

    quantized = {
        name
        for block in wrapper.simple_layer_modules(config, None)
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
        name.startswith(("vision_tower", "lm_head", "model.token_embedding", "model.norm"))
        for name in quantized
    )

    for layer in model.model.layers:
        for key in layer.state_dict():
            owner = key.rsplit(".", 1)[0] if key.endswith((".weight", ".bias")) else key
            spec = plan.find(owner)
            assert spec is not None, key
            if spec.quantize:
                assert owner in quantized, key
            else:
                assert set(spec.flags) & {"!", "?"}, key
        assert wrapper.awq_fold_declarations(layer) == []

    assert DotsOCRQModel.fusable is None
    assert wrapper.awq_fold_declarations(model.model.layers[0]) == []

    first = model.model.layers[0]
    assert first.self_attn.q.node_name == "q"
    assert first.self_attn.q.node_path == ".text.layer.0.attention.q"
    assert first.self_attn.out.node_path == ".text.layer.0.attention.out"
    assert first.mlp.gate.node_path == ".text.layer.0.mlp.gate"
    assert first.input_layernorm.node_name == "input_layernorm"
    assert first.input_layernorm.node_path == ".text.layer.0.input_layernorm"

    vision_block = model.vision_tower.layers[0]
    assert vision_block.self_attn.fused_qkv.node_name == "fused_qkv"
    assert vision_block.self_attn.fused_qkv.node_path == ".vision.layer.0.attention.fused_qkv"
    assert vision_block.self_attn.out.node_path == ".vision.layer.0.attention.out"
    assert vision_block.mlp.gate.node_path == ".vision.layer.0.mlp.gate"
    assert vision_block.input_layernorm.node_path == (
        ".vision.layer.0.input_layernorm"
    )
    assert model.vision_tower.patch_embedding.proj.node_path == (
        ".vision.patch_embedding.proj"
    )
    assert model.vision_tower.final_layernorm.node_path == (
        ".vision.final_layernorm"
    )
    assert model.vision_tower.merger.ln_q.node_path == ".vision.merger.ln_q"


def test_canonical_runtime_names_not_released_spellings():
    config = DotsOCRConfig.from_pretrained(FIXTURES)
    model = DotsOCRForCausalLM(config)
    state_keys = set(model.state_dict())
    assert "model.embed_tokens.weight" not in state_keys
    assert "model.token_embedding.weight" in state_keys
    assert "model.layers.0.self_attn.q_proj.weight" not in state_keys
    assert "model.layers.0.self_attn.q.weight" in state_keys
    assert "vision_tower.blocks.0.attn.qkv.weight" not in state_keys
    assert "vision_tower.layers.0.self_attn.fused_qkv.weight" in state_keys
    assert "vision_tower.blocks.0.attn.proj.weight" not in state_keys
    assert "vision_tower.layers.0.self_attn.out.weight" in state_keys
    assert not any(name.startswith("vision_tower.blocks.") for name in state_keys)
    assert "vision_tower.final_layernorm.weight" in state_keys
    assert not any("post_trunk_norm" in name for name in state_keys)
