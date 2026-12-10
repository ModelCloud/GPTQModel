# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_torch.lfm2 import StandaloneLfm2
from gptqmodel_torch.model_config import telechat_config


def test_lfm2_legacy_config_reconstructs_same_layers_and_logits():
    legacy = {
        "model_type": "lfm2", "vocab_size": 32, "hidden_size": 16, "num_attention_heads": 2,
        "num_key_value_heads": 1, "num_hidden_layers": 2, "block_ff_dim": 48,
        "block_multiple_of": 8, "full_attn_idxs": [1], "norm_eps": 0.003, "tie_embedding": True,
    }

    class DenseLfm2(StandaloneLfm2):
        dense_projections = True

    first = DenseLfm2(legacy)
    assert first.config["layers_hidden"] == 2 and first.config["vocab"] == 32
    assert {"num_hidden_layers", "vocab_size", "num_attention_heads", "num_key_value_heads"}.isdisjoint(first.config)
    assert first.config["attention_heads"] == 2 and first.config["key_value_heads"] == 1
    second = DenseLfm2(first.config)
    assert "intermediate_size" not in legacy
    assert first.config == second.config
    assert second.config["intermediate_size"] == 32
    assert second.config["layer_types"] == ["conv", "full_attention"]
    assert second.config["rms_norm_eps"] == 0.003
    second.load_state_dict(first.state_dict(), strict=True)
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        torch.testing.assert_close(first(ids).logits, second(ids).logits, rtol=0, atol=0)


def test_telechat_legacy_policy_survives_materialized_default_theta():
    legacy = {
        "model_type": "telechat", "n_embed": 64, "n_layer": 2, "n_head": 4,
        "torch_dtype": "bfloat16", "vocab_size": 96, "ffn_hidden_size": 96,
    }
    cfg = telechat_config(legacy)
    assert cfg["telechat_rope_precision"] == "float16"
    assert cfg["telechat_rope_policy"] == "legacy"
    assert cfg == telechat_config(cfg)
    modern = telechat_config({**legacy, "rope_theta": 1e6})
    assert modern["telechat_rope_precision"] == "bfloat16"
    assert modern["telechat_rope_policy"] == "modern"


def test_phimoe_legacy_longrope_round_trip():
    from gptqmodel_torch.phi_config import phimoe_config

    scaling = {
        "type": "longrope", "original_max_position_embeddings": 8,
        "short_mscale": 0.8, "long_mscale": 1.2, "short_factor": [1.0, 1.0], "long_factor": [2.0, 2.0],
    }
    legacy = {"architectures": ["PhiMoEForCausalLM"], "head_dim": 4, "rope_scaling": scaling}
    settings, checkpoint, rotary = phimoe_config(legacy)
    assert checkpoint["architectures"] == ["PhimoeForCausalLM"]
    assert checkpoint["rope_parameters"]["rope_type"] == "longrope"
    assert "rope_scaling" not in checkpoint
    assert settings["rope_parameters"]["rope_type"] == "default"
    assert rotary.short_factor == (1.0, 1.0)
    assert phimoe_config(checkpoint) == (settings, checkpoint, rotary)
    assert legacy["rope_scaling"]["type"] == "longrope"


def test_qwen_audio_and_omni_keep_their_checkpoint_token_precedence():
    from gptqmodel_torch.qwen_config import qwen2_audio_config, qwen25_omni_config

    tokens = {"audio_token_id": 71, "audio_token_index": 72}
    audio = qwen2_audio_config({"model_type": "qwen2_audio", **tokens})
    assert audio["audio_token_index"] == 72
    assert "audio_token_id" not in audio
    assert qwen2_audio_config(audio) == audio

    thinker = {**tokens, "text_config": {}, "vision_config": {}, "audio_config": {}}
    omni = qwen25_omni_config({"model_type": "qwen2_5_omni", "thinker_config": thinker})
    assert omni["thinker_config"]["audio_token_id"] == 71
    assert "audio_token_index" not in omni["thinker_config"]
    assert qwen25_omni_config(omni) == omni
    assert thinker["audio_token_index"] == 72


def test_conditional_media_tokens_preserve_distinct_nested_aliases():
    from types import SimpleNamespace

    from gptqmodel_torch.media_config import conditional_media_tokens

    config = SimpleNamespace(
        image_token_id=40, image_token_index=41,
        vision_config=SimpleNamespace(video_token_id=42),
        audio_config={"audio_token_index": 43, "audio_token_id": None},
    )
    assert conditional_media_tokens(config) == {40, 41, 42, 43}


def test_qwen2_vl_flat_checkpoint_normalizes_to_nested_config():
    from gptqmodel_torch.qwen_config import qwen2_vl_config

    family = "qwen2_5_vl"
    architecture = "Qwen2_5_VLForConditionalGeneration"
    flat = {"model_type": family, "hidden_size": 80, "rope_scaling": {"type": "mrope"}}
    normalized = qwen2_vl_config(flat, family, architecture)
    assert normalized["text_config"]["hidden_size"] == 80
    assert normalized["text_config"]["rope_parameters"]["rope_type"] == "default"
    assert normalized["vision_config"]["tokens_per_second"] == 4
    assert normalized == qwen2_vl_config(normalized, family, architecture)
    assert "text_config" not in flat


def test_headless_qwen2_vl_rebuilds_with_checkpoint_rotary_sections():
    from gptqmodel_torch.qwen2_vl import StandaloneQwenVLText

    config = {
        "model_type": "qwen2_vl_text", "hidden_size": 32, "intermediate_size": 64, "vocab_size": 64,
        "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
        "rope_scaling": {"type": "mrope", "mrope_section": [2, 3, 3]},
        "quantization_config": {"bits": 4, "group_size": 32, "quant_method": "awq"},
    }
    with torch.device("meta"):
        first = StandaloneQwenVLText(config)
        second = StandaloneQwenVLText(first.config)
    assert first.config == second.config
    assert second.sections == (2, 3, 3)


def test_exaone45_normalizes_nested_checkpoint_without_mutation():
    from gptqmodel_torch.exaone_config import exaone45_config

    text = {"model_type": "exaone4_5_text", "hidden_size": 64, "tie_word_embeddings": True}
    vision = {"out_hidden_size": 64, "rope_parameters": {"rope_theta": 8192}}
    checkpoint = {"model_type": "exaone4_5", "text_config": text, "vision_config": vision}
    normalized = exaone45_config(checkpoint)
    assert normalized["text_config"]["model_type"] == "exaone4"
    assert normalized["text_config"]["tie_word_embeddings"] is False
    assert normalized["vision_config"]["key_value_heads"] == 8
    assert normalized["vision_config"]["rope_parameters"]["rope_theta"] == 8192
    assert exaone45_config(normalized) == normalized
    assert text["tie_word_embeddings"] is True
    assert "num_key_value_heads" not in vision


def test_headless_glm4v_moe_round_trips_custom_rotary_sections():
    from gptqmodel_torch.glm_vision import StandaloneGlm4VMoeText

    config = {
        "model_type": "glm4v_moe_text", "num_hidden_layers": 1, "hidden_size": 32, "intermediate_size": 64,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "vocab_size": 64,
        "num_local_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
        "rope_scaling": {"mrope_section": [2, 1, 1], "partial_rotary_factor": 0.5},
        "quantization_config": {"bits": 4, "group_size": 32, "quant_method": "awq"},
    }
    with torch.device("meta"):
        first = StandaloneGlm4VMoeText(config)
        second = StandaloneGlm4VMoeText(first.config)
    assert first.config == second.config
    assert second.sections == (2, 1, 1)
    assert second.config["n_routed_experts"] == 4
    assert "n_routed_experts" not in config


def test_hy_v3_legacy_and_canonical_routing_settings_agree():
    from gptqmodel_torch.grouped_expert_config import hy_v3_config

    common = {"model_type": "hy_v3", "num_hidden_layers": 3, "num_experts_per_tok": 2}
    legacy = dict(common, num_experts=12, num_shared_experts=2, router_scaling_factor=1.5, route_norm=False)
    canonical = dict(common, n_routed_experts=12, n_shared_experts=2, routed_scaling_factor=1.5, norm_topk_prob=False)
    normalized = hy_v3_config(canonical)
    converted = hy_v3_config(legacy)
    assert normalized == converted
    assert "num_experts" not in normalized
    assert normalized == hy_v3_config(normalized)
    assert normalized["mlp_layer_types"] == ["dense", "sparse", "sparse"]


def test_zamba2_checkpoint_layer_alias_survives_normalization():
    from gptqmodel_torch.hybrid_config import zamba2_config

    config = {"hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4}
    schedule = ["mamba", "hybrid"]
    old = zamba2_config({**config, "layers_block_type": schedule})
    new = zamba2_config({**config, "layer_types": schedule})
    assert new == old
    assert new["memory_owners"] == (1,)
    assert zamba2_config(new) == new


def test_olmo3_legacy_rope_and_layer_schedule_normalize_together():
    from gptqmodel_torch.dense_decoder_config import olmo3_config

    legacy = {"num_hidden_layers": 4, "rope_scaling": {"type": "linear", "factor": 2}}
    schedule = ["sliding_attention"] * 3 + ["full_attention"]
    settings = olmo3_config(legacy)
    assert settings["layer_types"] == schedule
    assert settings["rope_parameters"] == {"sliding_attention": {}, "full_attention": legacy["rope_scaling"]}
    assert olmo3_config(settings) == settings
    assert "layer_types" not in legacy


def test_gemma_activation_alias_is_resolved_by_model_family():
    from gptqmodel_torch.gemma_config import gemma_mlp_activation

    assert gemma_mlp_activation({"model_type": "gemma", "hidden_act": "gelu"}) == "gelu_pytorch_tanh"
    assert gemma_mlp_activation({"model_type": "gemma2", "hidden_activation": "gelu"}) == "gelu"


def test_gemma4_schedule_and_rotary_defaults_round_trip_without_mutation():
    from gptqmodel_torch.gemma_config import gemma4_decoder_config

    source = {
        "model_type": "gemma4_text", "num_hidden_layers": 2, "layer_types": ["sliding_attention"] * 2,
        "rope_parameters": {"sliding_attention": {"rope_theta": 10000}, "full_attention": {"rope_theta": 500000}},
    }
    options = {"final_full_attention": True}
    cfg = gemma4_decoder_config(source, "gemma4_text", "Gemma4ForCausalLM", **options)
    assert cfg["layer_types"] == ["sliding_attention", "full_attention"]
    assert cfg["rope_parameters"]["full_attention"]["partial_rotary_factor"] == 1
    assert gemma4_decoder_config(cfg, "gemma4_text", "Gemma4ForCausalLM", **options) == cfg
    assert source["layer_types"] == ["sliding_attention"] * 2
    assert "partial_rotary_factor" not in source["rope_parameters"]["full_attention"]

def test_checkpoint_dimensions_keep_family_geometry_and_opaque_metadata():
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    metadata = {"hidden_size": 4, "vocab_size": [1, 2], "num_hidden_layers": {"custom": True}}
    source = {
        "model_type": "lfm3_omni",
        "text_config": {"model_type": "chatglm", "num_layers": 3, "vocab_size": 95, "padded_vocab_size": 96},
        "audio_encoder_config": {"text_config": {"num_hidden_layers": 2, "vocab_size": 4}},
        "quantization_config": metadata,
    }
    normalized = model_dimensions(source)
    assert normalized["text_config"] == {"model_type": "chatglm", "layers_hidden": 3, "vocab": 96}
    assert normalized["audio_encoder_config"]["text_config"] == {"layers_hidden": 2, "vocab": 4}
    assert normalized["quantization_config"] is metadata
    assert model_dimensions(normalized) == normalized
    assert checkpoint_dimensions(normalized, source=source) == source
    with pytest.raises(ValueError, match="Conflicting"):
        model_dimensions({"num_hidden_layers": 4, "layers_hidden": 2})


def test_longcat_checkpoint_counts_pairs_and_model_config_counts_layers():
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    source = {"model_type": "longcat_flash", "num_layers": 3}
    normalized = {"model_type": "longcat_flash", "layers_hidden": 6}
    assert model_dimensions(source) == normalized
    assert checkpoint_dimensions(normalized) == source
    with pytest.raises(ValueError, match="paired"):
        checkpoint_dimensions({**normalized, "layers_hidden": 3})


def test_xlstm_explicit_block_count_overrides_the_checkpoint_default():
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    source = {"model_type": "xlstm", "num_hidden_layers": 32, "num_blocks": 3}
    normalized = {"model_type": "xlstm", "layers_hidden": 3}
    assert model_dimensions(source) == normalized
    assert checkpoint_dimensions(normalized, source=source) == source

def test_multimodal_stack_depths_keep_their_published_schema():
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    source = {
        "model_type": "qwen2_5_omni",
        "thinker_config": {
            "text_config": {"num_hidden_layers": 3},
            "audio_config": {"encoder_layers": 4},
            "vision_config": {"depth": 5, "spatial_merge_size": 2},
        },
    }
    normalized = model_dimensions(source)
    thinker = normalized["thinker_config"]
    assert [thinker[k]["layers_hidden"] for k in ("text_config", "audio_config", "vision_config")] == [3, 4, 5]
    assert checkpoint_dimensions(normalized) == source


@pytest.mark.parametrize(("family", "head_key"), [("qwen2", "num_attention_heads"), ("gpt2", "n_head"), ("dbrx", "n_heads")])
def test_attention_geometry_accepts_either_schema_and_preserves_opaque_fields(family, head_key):
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    metadata = {"num_attention_heads": "vendor metadata", "num_experts": [3, 2, 1]}
    wire = {"model_type": family, head_key: 8, "num_key_value_heads": 2, "quantization_config": metadata}
    runtime = {"model_type": family, "attention_heads": 8, "key_value_heads": 2, "quantization_config": metadata}
    assert model_dimensions(wire) == model_dimensions(runtime) == runtime
    assert checkpoint_dimensions(runtime, source=wire) == wire
    assert checkpoint_dimensions(runtime) == wire
    with pytest.raises(ValueError, match="Conflicting"):
        model_dimensions({**wire, "attention_heads": 4})


def test_nested_head_schemas_preserve_effective_and_configured_counts():
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    source = {"model_type": "qwen2_vl", "vision_config": {"num_heads": 4},
              "text_config": {"model_type": "falcon", "num_attention_heads": 8,
                              "num_kv_heads": 8, "num_key_value_heads": 1}}
    normalized = model_dimensions(source)
    assert normalized["text_config"] == {"model_type": "falcon", "attention_heads": 8,
                                          "configured_key_value_heads": 8, "key_value_heads": 1}
    assert normalized["vision_config"] == {"attention_heads": 4}
    assert checkpoint_dimensions(normalized) == source


def test_llama_and_phi3_longrope_tables_cross_context_per_request():
    from gptqmodel_torch.model_config import _rope_config
    from gptqmodel_torch.nn import longrope_tables
    from gptqmodel_torch.phi_config import phi3_config

    options = {
        "hidden_size": 4, "attention_heads": 1, "max_position_embeddings": 16,
        "rope_parameters": {"rope_type": "longrope", "original_max_position_embeddings": 8,
                            "short_factor": [1, 1], "long_factor": [2, 4], "attention_factor": 1.25},
    }
    llama = _rope_config({"model_type": "llama", **options})["longrope"]
    _, phi, width = phi3_config({"model_type": "phi3", **options})
    assert llama == phi
    ids = torch.tensor([[7], [8]])
    cos, sin = longrope_tables(ids, ids, width, llama, torch.float32)
    phases = torch.tensor([[7., 0.07], [4., 0.02]]).repeat(1, 2)[:, None, None, :]
    torch.testing.assert_close(cos, phases.cos() * 1.25)
    torch.testing.assert_close(sin, phases.sin() * 1.25)


@pytest.mark.parametrize("query_rank", [None, 32])
def test_latent_projection_normalizes_direct_and_low_rank_queries(query_rank):
    from gptqmodel_torch.deepseek_config import deepseek_config
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    source = {"model_type": "deepseek_v3", "layers_hidden": 4, "latent_projection": {"query_rank": query_rank, "value_dim": 96}}
    settings = deepseek_config(model_dimensions(source), "deepseek_v3")
    projection = settings["latent_projection"]
    assert (projection.query_rank, projection.value_dim, projection.rotary_dim) == (query_rank, 96, 64)
    assert projection.wire_fields.keys().isdisjoint(settings)
    wire = checkpoint_dimensions(settings)
    assert wire["q_lora_rank"] == query_rank and wire["v_head_dim"] == 96
    assert "latent_projection" not in wire
    with pytest.raises(ValueError, match="Conflicting"):
        model_dimensions({**source, "v_head_dim": 32})


@pytest.mark.parametrize("family", ["qwen2_5_vl", "qwen2_5_omni_thinker", "exaone4_5"])
def test_windowed_vision_schedule_round_trips_both_forms(family):
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    flat = {"window_size": 24, "fullatt_block_indexes": [1, 3]}
    grouped = {"attention_window": {"pixels": 24, "full_attention_layers": [1, 3]}}
    source = {"model_type": family, "vision_config": flat}
    cfg = model_dimensions(source)
    assert cfg == model_dimensions({"model_type": family, "vision_config": grouped})
    assert checkpoint_dimensions(cfg, source=source) == source
    assert cfg["vision_config"]["attention_window"].full_attention_layers == [1, 3]
