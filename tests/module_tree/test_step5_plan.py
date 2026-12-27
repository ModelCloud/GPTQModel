# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native Step-5 text and multimodal module ownership and planning."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.definitions.step5 import Step5TextQModel, Step5VLQModel
from gptqmodel.models.loader import _convert_model_with_defuser
from gptqmodel.models.moe_lifecycle import GateUpDownMoELifecycleHooks
from gptqmodel.models.ports.step5 import (
    Step5Config,
    Step5ForCausalLM,
    Step5ForConditionalGeneration,
    Step5TextConfig,
    Step5VisionConfig,
)
from gptqmodel.utils.model import MODALITY


SPARSE = {
    "enabled": True,
    "proxy_dim": 16,
    "sparse_indexer_rope_dim": 8,
    "sparse_indexer_num_heads": 2,
    "sparse_indexer_num_k_heads": 1,
    "num_provider_groups": 2,
    "topk": 2,
    "region_block_size": 8,
    "apply_to_layer_types": ["full_attention"],
}


def _text_payload():
    return {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_nextn_predict_layers": 1,
        "num_attention_heads": 4,
        "num_attention_groups": 2,
        "head_dim": 8,
        "moe_num_experts": 4,
        "moe_top_k": 2,
        "moe_intermediate_size": 16,
        "share_expert_dim": 16,
        "max_position_embeddings": 128,
        "sliding_window": 8,
        "layer_types": [
            "sliding_attention",
            "full_attention",
            "full_attention",
        ],
        "moe_layer_list": [1],
        "moe_layers_enum": "1",
        "rope_theta": 10000.0,
        "partial_rotary_factors": 1.0,
        "swiglu_limits": 7.0,
        "swiglu_limits_shared": 7.0,
        "sparse_config": SPARSE,
        "pad_token_id": 0,
        "bos_token_id": 0,
        "eos_token_id": [1, 2],
        "tie_word_embeddings": False,
    }


def _tiny_text_model():
    config = Step5TextConfig(**_text_payload())
    config._attn_implementation = "eager"
    return config, Step5ForCausalLM(config).eval()


def _tiny_vl_model():
    text = Step5TextConfig(**_text_payload())
    vision = Step5VisionConfig(
        width=16,
        layers=1,
        heads=2,
        num_channels=3,
        image_size=16,
        patch_size=4,
        mlp_ratio=2.0,
        use_cls_token=False,
        use_ln_pre=True,
        use_ln_post=False,
        use_abs_posemb=True,
        use_rope2d=True,
        ls_init_value=0.1,
    )
    config = Step5Config(
        text_config=text,
        vision_config=vision,
        image_token_id=60,
        image_token_len=4,
        patch_token_len=1,
        projector_bias=False,
        vision_select_layer=-1,
    )
    config._attn_implementation = "eager"
    return config, Step5ForConditionalGeneration(config).eval()


def test_registry_loader_and_declaration_contract():
    assert MODEL_MAP["step5"] is Step5TextQModel
    assert MODEL_MAP["step5_vl"] is Step5VLQModel
    assert issubclass(Step5VLQModel, Step5TextQModel)

    for definition, config_class, model_class in (
        (
            Step5TextQModel,
            "gptqmodel.models.ports.step5.configuration_step5.Step5TextConfig",
            "gptqmodel.models.ports.step5.modeling_step5.Step5ForCausalLM",
        ),
        (
            Step5VLQModel,
            "gptqmodel.models.ports.step5.configuration_step5.Step5Config",
            "gptqmodel.models.ports.step5.modeling_step5.Step5ForConditionalGeneration",
        ),
    ):
        assert definition.loader.config_class == config_class
        assert definition.loader.model_class == model_class
        assert definition.loader.tokenizer_class == (
            "gptqmodel.models.ports.native.auto.NativeTokenizer"
        )
        assert definition.loader.processor_class is None
        assert definition.require_trust_remote_code is False
        assert definition.require_load_processor is False
        assert definition.fusable is None
        assert definition.layer_modules_strict is False
        assert definition.dynamic_expert_index == "experts"
        assert isinstance(definition.moe_lifecycle_hooks, GateUpDownMoELifecycleHooks)
        assert definition.pre_lm_head_norm_module == "model.final_layernorm"
        assert definition.rotary_embedding == "model.rotary_emb"
        assert Step5TextQModel.__new__(Step5TextQModel).awq_fold_declarations(
            None
        ) == []

    assert Step5TextQModel.modality == [MODALITY.TEXT]
    assert Step5VLQModel.modality == [MODALITY.TEXT, MODALITY.IMAGE_TO_TEXT]
    assert Step5TextQModel.get_moe_module_name() == ["mlp"]
    assert Step5TextQModel.get_norm_modules() == [
        "input_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
        "self_attn.indexer.q_norm",
        "self_attn.indexer.k_norm",
        "post_attention_layernorm",
    ]


def test_text_plan_covers_every_linear_and_excludes_fixed_modules():
    config, model = _tiny_text_model()
    assert _convert_model_with_defuser(Step5TextQModel, model, cleanup_original=True)
    definition = Step5TextQModel(model=model, quantized=False, quantize_config=None)
    plan = definition.module_plan()
    declared = {
        name
        for block in definition.simple_layer_modules(
            model_config=config, quantize_config=SimpleNamespace(dynamic=None)
        )
        for name in block
        if not name.endswith(":!") and ":" not in name
    }
    assert "mlp.experts.0.gate" in declared
    assert "mlp.shared_experts.down" in declared
    assert "self_attn.gate" not in declared

    assert tuple(plan.expert_containers()) == ("mlp.experts",)
    assert tuple(spec.template for spec in plan.moe_roots()) == ("mlp",)
    assert tuple(plan.shared_expert_containers()) == ("mlp.shared_experts",)
    assert plan.roles("self_attn.q") == ("q",)
    assert plan.roles("self_attn.out") == ("o",)
    assert plan.roles("mlp.experts.0.down") == ("down",)
    assert not plan.find("self_attn.gate").quantize
    assert not plan.find("self_attn.q_norm").quantize
    assert not plan.find("mlp.router").quantize
    assert not plan.find("self_attn.indexer.q").quantize
    assert not plan.find("self_attn.ssmax_s").quantize

    resolved = set()
    for layer in model.model.layers:
        for key in layer.state_dict():
            owner = None
            module = None
            for cut in range(key.count("."), 0, -1):
                prefix = ".".join(key.split(".")[:cut])
                try:
                    module = layer.get_submodule(prefix)
                except AttributeError:
                    continue
                owner = prefix
                break
            assert owner is not None, key
            spec = plan.find(key) or plan.find(owner)
            assert spec is not None, f"undeclared checkpoint owner: {owner}"
            if isinstance(module, nn.Linear):
                if owner in declared:
                    assert spec.quantize, owner
                    resolved.add(owner)
                else:
                    assert not spec.quantize, owner
            else:
                assert not spec.quantize, owner
    assert resolved == declared


def test_multimodal_plan_excludes_vision_projector_and_preserves_base_modules():
    config, model = _tiny_vl_model()
    assert _convert_model_with_defuser(Step5VLQModel, model, cleanup_original=True)
    definition = Step5VLQModel(model=model, quantized=False, quantize_config=None)
    plan = definition.module_plan()

    # Vision and projector are outside the decoder tree and stay unquantized.
    assert plan.find("vision_model.patch_embedding") is None
    assert plan.find("modality_projector") is None
    assert plan.find("mlp.experts.0.gate") is not None
    assert plan.find("mlp.experts.0.gate").quantize

    bases = Step5VLQModel.get_base_modules(model)
    assert "model.token_embedding" in bases
    assert "model.final_layernorm" in bases
    assert "model.rotary_emb" in bases
    assert "vision_model" in bases
    assert "modality_projector" in bases
    assert "lm_head" in bases

    configs = Step5VLQModel.calibration_device_modules
    for module_name in (
        "model.token_embedding",
        "model.final_layernorm",
        "model.rotary_emb",
        "vision_model",
        "modality_projector",
    ):
        assert module_name in configs


def test_out_of_model_tensors_cover_prediction_layers():
    config, model = _tiny_text_model()
    definition = Step5TextQModel(model=model, quantized=False, quantize_config=None)
    assert definition.out_of_model_tensors == {
        "prefixes": ["model.layers.2"],
    }
    config.num_nextn_predict_layers = 0
    assert definition.out_of_model_tensors is None


def test_defused_moe_forward_matches_packed_experts():
    _, model = _tiny_text_model()
    ids = torch.tensor([[3, 8, 7, 12, 33, 9, 14, 5, 6, 11]])
    with torch.inference_mode():
        before = model(input_ids=ids, use_cache=False).logits
    assert _convert_model_with_defuser(Step5TextQModel, model, cleanup_original=True)
    with torch.inference_mode():
        after = model(input_ids=ids, use_cache=False).logits
    torch.testing.assert_close(after, before, atol=1e-6, rtol=1e-5)


def test_multimodal_forward_on_meta_tensors_does_not_require_checkpoint_files():
    config, model = _tiny_vl_model()
    with torch.device("meta"):
        meta_model = Step5ForConditionalGeneration(config)
    assert all(tensor.device.type == "meta" for tensor in meta_model.state_dict().values())
    assert isinstance(meta_model, Step5ForConditionalGeneration)
