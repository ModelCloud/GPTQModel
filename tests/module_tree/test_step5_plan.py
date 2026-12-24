# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Module-plan and checkpoint ownership checks for Step-5 Preview."""

from __future__ import annotations

import json
from pathlib import Path

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.step5 import (
    Step5TextQModel,
    Step5VLQModel,
)
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.ports.step5 import (
    Step5Config,
    Step5ForCausalLM,
    Step5ForConditionalGeneration,
    Step5TextConfig,
    Step5VisionConfig,
)


def _text_config() -> Step5TextConfig:
    return Step5TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_attention_groups=2,
        head_dim=8,
        max_seq_len=64,
        use_moe=True,
        moe_num_experts=4,
        moe_top_k=2,
        moe_intermediate_size=6,
        share_expert_dim=6,
        moe_layer_list=[1],
        moe_layers_enum="1",
        layer_types=["sliding_attention", "full_attention"],
        rope_theta=[10000.0, 10000000.0],
        partial_rotary_factors=[1.0, 0.5],
        swiglu_limits=[7.0, 7.0],
        swiglu_limits_shared=[7.0, 7.0],
        sparse_config={
            "enabled": True,
            "proxy_dim": 8,
            "sparse_indexer_rope_dim": 4,
            "sparse_indexer_num_heads": 2,
            "sparse_indexer_num_k_heads": 1,
            "num_provider_groups": 2,
            "topk": 1,
            "region_block_size": 2,
        },
    )


def test_registry_and_registered_blocks_match_fixture():
    assert MODEL_MAP["step5"] is Step5TextQModel
    assert MODEL_MAP["step5_vl"] is Step5VLQModel
    fixture = json.loads(
        (Path(__file__).parent / "fixtures/registered_module_plans.json").read_text()
    )
    for model_type, definition in (
        ("step5", Step5TextQModel),
        ("step5_vl", Step5VLQModel),
    ):
        assert fixture["models"][model_type] == definition.__name__
        expected = fixture["cases"][f"{definition.__name__}/gptq"]
        blocks = definition.build_layer_modules(
            definition.module_tree, include_capture_only=True
        )
        assert blocks == expected["blocks"]


def test_every_text_checkpoint_weight_has_an_owner():
    config = _text_config()
    model = Step5ForCausalLM(config).eval()
    assert _convert_model_with_defuser(
        Step5TextQModel, model, cleanup_original=False
    )
    wrapper = Step5TextQModel(
        model=model, quantized=False, quantize_config=None
    )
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
        "mlp.shared_experts.gate",
        "mlp.shared_experts.up",
        "mlp.shared_experts.down",
        *{
            f"mlp.experts.{expert}.{projection}"
            for expert in range(4)
            for projection in ("gate", "up", "down")
        },
    }
    assert not any("vision_model" in name for name in quantized)
    assert not any("modality_projector" in name for name in quantized)
    assert not any("lm_head" in name for name in quantized)
    assert not any("token_embedding" in name for name in quantized)
    assert all(
        wrapper.awq_fold_declarations(layer) == []
        for layer in model.model.layers
    )

    for layer in model.model.layers:
        for key in layer.state_dict():
            owner = (
                key.rsplit(".", 1)[0]
                if key.endswith((".weight", ".bias"))
                else key
            )
            spec = plan.find(owner)
            assert spec is not None, key
            if spec.quantize:
                assert owner in quantized, key
            else:
                assert set(spec.flags) & {"!", "?"}, key


def test_multimodal_mtp_layers_are_preserved_out_of_model():
    text_config = _text_config()
    text_config.nextn_predict_layers = 3
    text_config.layer_types.extend(
        ["sliding_attention", "sliding_attention", "sliding_attention"]
    )
    text_config.rope_theta.extend([10000.0, 10000.0, 10000.0])
    text_config.partial_rotary_factors.extend([1.0, 1.0, 1.0])
    text_config.swiglu_limits.extend([7.0, 7.0, 7.0])
    text_config.swiglu_limits_shared.extend([7.0, 7.0, 7.0])
    outer = Step5Config(
        text_config=text_config,
        vision_config=Step5VisionConfig(
            image_size=8,
            patch_size=4,
            width=8,
            layers=1,
            heads=2,
            mlp_ratio=2.0,
        ),
        image_token_id=30,
        image_token_len=1,
        patch_token_len=1,
    )
    model = Step5ForConditionalGeneration(outer).eval()
    wrapper = Step5VLQModel(
        model=model, quantized=False, quantize_config=None
    )
    assert wrapper.out_of_model_tensors == {
        "prefixes": [
            "model.layers.2",
            "model.layers.3",
            "model.layers.4",
        ]
    }
    assert wrapper.fusable is None
    assert model.model.layers[0].self_attn.q.node_path == ".text.layer.0.attention.q"
    vision_qkv = model.vision_model.layers[0].self_attn.fused_qkv
    assert vision_qkv.node_name == "fused_qkv"
    assert vision_qkv.node_path == ".vision.layer.0.attention.fused_qkv"
    quantized = {
        name
        for block in wrapper.simple_layer_modules(text_config, None)
        for name in block
    }
    assert "mlp.experts.0.gate" in quantized
    assert "mlp.shared_experts.down" in quantized
    assert not any(
        "vision_model" in name
        or "modality_projector" in name
        or "lm_head" in name
        or "token_embedding" in name
        for name in quantized
    )
    assert all(
        wrapper.awq_fold_declarations(layer) == []
        for layer in model.model.layers
    )
