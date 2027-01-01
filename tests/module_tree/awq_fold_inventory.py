# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Meta-device inventory of every MODEL_MAP definition's effective AWQ fold plan.

For each model type and each config variant listed in ``CONFIG_VARIANTS`` this
builds the real vendored model on ``meta`` through the definition's own
``LocalModelLoader.load_config`` and ``build_shell_model``, runs the normal
Defuser conversion, binds the AWQ effective module tree to a constructor-free
wrapper (the ``tests/awq_neutrality.py`` pattern, so no tokenizer/processor is
loaded), then calls the current ``awq_get_modules_for_scaling`` on every
decoder layer with synthesized meta input features.

Each emitted group is then given the outcome ``AWQProcessor._quantize_layer``
assigns it structurally, in the same order:

* ``raise``: the planner raises or ``fold_rules.check_layer`` finds a
  conflict; the whole layer aborts (recorded on the layer, groups kept for
  review);
* ``drop:width``: ``check_layer``'s Linear->Linear width drop (clip + default
  quantization, no scale);
* ``drop:missing-feature``: a member has no captured input;
* ``fallback``: ``fold_rules.check_replay`` rejects the group (the members use
  the configured plain-quantization fallback);
* ``raise:assert``: a multi-target group with no replay boundary, which trips
  ``_search_best_scale``'s ``len(layers) == 1`` assertion;
* ``applyskip``: ``apply_scale`` skips a source ``is_foldable_source`` rejects;
* ``ok``: the group is searched and folded.

Data-dependent outcomes (starved experts, empty captures, unresolvable gain
offsets) are out of scope: every quantized module and every captured MoE root
is assumed to have rows.

Regenerate the fixture (CPU only, no downloads, about two minutes on 32 cores)::

    HF_HUB_OFFLINE=1 python -P tests/module_tree/awq_fold_inventory.py --write

``--check`` compares a fresh run with the committed fixture instead, and
``--types a,b`` limits either mode to some model types.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace


FIXTURE = Path(__file__).resolve().parent / "fixtures" / "awq_fold_plans.json"
TESTS_DIR = Path(__file__).resolve().parents[1]

_PORTS = "fixtures/ports/"


def _released(path, *key):
    return {"fixture": _PORTS + path, "key": list(key)} if key else {"fixture": _PORTS + path}


# Config variants per model type. ``"default"`` (``{"model_type": ...}``, the
# config class defaults) is built for every type unless the type lists its own
# ``"default"``. A spec may name a JSON ``fixture`` under ``tests/`` (``key``
# descends into it) and ``overrides`` applied on top (shallow). Every other
# variant exists because a definition or the generic planner branches on that
# field, or because the repository pins a released config for the definition.
_STEP5_TEXT_OVERRIDES = {
    "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
    "num_hidden_layers": 4, "num_nextn_predict_layers": 0,
    "num_attention_heads": 4, "num_attention_groups": 2, "head_dim": 8,
    "moe_num_experts": 3, "moe_top_k": 2, "moe_intermediate_size": 16, "share_expert_dim": 16,
    "max_position_embeddings": 128, "max_seq_len": 128, "sliding_window": 4,
    "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
    "moe_layer_list": [2, 3], "moe_layers_enum": "2,3",
    "rope_theta": 10000.0, "partial_rotary_factors": 1.0,
    "rope_scaling": {"rope_type": "llama3", "factor": 2.0, "original_max_position_embeddings": 64,
                     "low_freq_factor": 1.0, "high_freq_factor": 8.0},
    "yarn_only_types": ["full_attention"],
    "swiglu_limits": 7.0, "swiglu_limits_shared": 7.0,
    "sparse_config": {"enabled": True, "proxy_dim": 16, "sparse_indexer_rope_dim": 8,
                      "sparse_indexer_num_heads": 2, "sparse_indexer_num_k_heads": 1,
                      "num_provider_groups": 2, "topk": 2, "region_block_size": 8,
                      "apply_to_layer_types": ["full_attention"]},
    "use_moe": True, "use_head_wise_attn_gate": True, "pad_token_id": 0, "eos_token_id": 2,
}
_STEP5_VL_OVERRIDES = {
    "text_config": {**_STEP5_TEXT_OVERRIDES, "model_type": "step5"},
    "vision_config": {
        "width": 16, "layers": 1, "heads": 2, "num_channels": 3, "image_size": 16, "patch_size": 4,
        "mlp_ratio": 2.0, "use_cls_token": False, "use_ln_pre": True, "use_ln_post": False,
        "use_abs_posemb": True, "use_rope2d": True, "ls_init_value": 0.1,
    },
    "image_token_id": 60, "image_token_len": 4, "patch_token_len": 1,
    "projector_bias": False, "vision_select_layer": -1,
}
CONFIG_VARIANTS: dict[str, dict[str, dict]] = {
    "table-transformer": {"default": _released("table_transformer/config.json")},
    "deformable_detr": {"default": _released("deformable_detr/config.json")},
    "conditional_detr": {"default": _released("conditional_detr/config.json")},
    "lw_detr": {"default": _released("lw_detr/config.json")},
    "dab-detr": {"default": _released("dab_detr/config.json")},
    "detr": {"default": _released("detr/config.json")},
    "rt_detr": {"default": _released("rt_detr/r18vd.json")},
    "pp_doclayout_v2": {"default": _released("pp_doclayout_v2/config.json")},
    "pp_doclayout_v3": {"default": _released("pp_doclayout_v3/config.json")},
    "pp_doclayout_v4": {"default": _released("pp_doclayout_v4/config.json")},
    "rt_detr_v2": {"default": _released("rt_detr_v2/r18vd.json")},
    "owlvit": {"default": _released("owlvit/config.json")},
    "owlvit_text_model": {"default": _released("owlvit_text_model/config.json")},
    "owlvit_vision_model": {"default": _released("owlvit_vision_model/config.json")},
    "owlv2": {"default": _released("owlv2/config.json")},
    "owlv2_text_model": {"default": _released("owlv2_text_model/config.json")},
    "owlv2_vision_model": {"default": _released("owlv2_vision_model/config.json")},
    "yolos": {"default": _released("yolos/config.json")},
    "d_fine": {"default": _released("d_fine/config.json")},
    "deimv2": {"default": _released("deimv2/config.json")},
    "vits": {"default": _released("vits/mms_tts_eng.json")},
    "fsmt": {"default": _released("fsmt/config.json")},
    "switch_transformers": {"default": _released("switch_transformers/config.json")},
    "vibevoice_asr": {"default": _released("vibevoice_asr/config.json")},
    "audioflamingo3": {"default": _released("audioflamingo3/config.json")},
    "musicflamingo": {"default": _released("musicflamingo/config.json")},
    "granite4_vision": {"default": _released("granite4_vision/config.json")},
    "grounding-dino": {"default": _released("grounding_dino/config.json")},
    "kyutai_speech_to_text": {"default": _released("kyutai_speech_to_text/config.json")},
    "audio-spectrogram-transformer": {"default": _released("ast/config.json")},
    "swin2sr": {"default": _released("swin2sr/config.json")},
    "swinv2": {"default": _released("swinv2/config.json")},
    "focalnet": {"default": _released("focalnet/config.json")},
    "convnext": {"default": _released("convnext/config.json")},
    "superglue": {"default": _released("superglue/config.json")},
    "lightglue": {"default": _released("lightglue/config.json")},
    "swiftformer": {"default": _released("swiftformer/config.json")},
    "convnextv2": {"default": _released("convnextv2/config.json")},
    "hiera": {"default": _released("hiera/config.json")},
    "sam": {"default": _released("sam/config.json")},
    "sam_vision_model": {"default": _released("sam/config.json", "vision_config")},
    "sam_hq": {"default": _released("sam_hq/config.json")},
    "sam_hq_vision_model": {"default": _released("sam_hq/config.json", "vision_config")},
    "sam2_video": {"default": _released("sam2_video/config.json")},
    "sam2_vision_model": {"default": _released("sam2_vision_model/config.json")},
    "seggpt": {"default": _released("seggpt/config.json")},
    "vitmatte": {"default": _released("vitmatte/config.json")},
    "vitpose_backbone": {"default": _released("vitpose/plus/config.json", "backbone_config")},
    "vitpose": {"default": _released("vitpose/config.json")},
    "mobilevit": {"default": _released("mobilevit/config.json")},
    "levit": {"default": _released("levit/config.json")},
    "cvt": {"default": _released("cvt/config.json")},
    "maskformer": {"default": _released("maskformer/config.json")},
    "mask2former": {"default": _released("mask2former/config.json")},
    "swin": {"default": _released("swin/config.json")},
    "beit": {"default": _released("beit/config.json")},
    "data2vec-vision": {"default": _released("data2vec_vision/config.json")},
    "deit": {"default": _released("deit/config.json")},
    "videomae": {"default": _released("videomae/config.json")},
    "vivit": {"default": _released("vivit/config.json")},
    "timesformer": {"default": _released("timesformer/config.json")},
    "vit_mae": {"default": _released("vit_mae/config.json")},
    "clip": {"default": _released("clip/config.json")},
    "clip_text_model": {"default": _released("clip/config.json", "text_config")},
    "clip_vision_model": {"default": _released("clip_vision_model/config.json")},
    "xclip": {"default": _released("xclip/config.json")},
    "xclip_vision_model": {"default": _released("xclip_vision_model/config.json")},
    "xclip_text_model": {"default": _released("xclip_text_model/config.json")},
    "siglip": {"default": _released("siglip/config.json")},
    "siglip_text_model": {"default": _released("siglip_text_model/config.json")},
    "siglip2_text_model": {"default": _released("siglip2_text_model/config.json")},
    "siglip_vision_model": {"default": _released("siglip_vision_model/config.json")},
    "siglip2_vision_model": {"default": _released("siglip2_vision_model/config.json")},
    "flava": {"default": _released("flava/config.json")},
    "flava_image_model": {"default": _released("flava/config.json", "image_config")},
    "flava_text_model": {"default": _released("flava/config.json", "text_config")},
    "flava_multimodal_model": {"default": _released("flava/config.json", "multimodal_config")},
    "altclip": {"default": _released("altclip/config.json")},
    "altclip_text_model": {"default": _released("altclip/config.json", "text_config")},
    "altclip_vision_model": {"default": _released("altclip/config.json", "vision_config")},
    "chinese_clip": {"default": _released("chinese_clip/config.json")},
    "chinese_clip_text_model": {"default": _released("chinese_clip/config.json", "text_config")},
    "chinese_clip_vision_model": {"default": _released("chinese_clip_vision_model/config.json")},
    "clap": {"default": _released("clap/config.json")},
    "clap_audio_model": {"default": _released("clap/config.json", "audio_config")},
    "clap_text_model": {"default": _released("clap/config.json", "text_config")},
    "layoutlm": {"default": _released("layoutlm/config.json")},
    "lxmert": {"default": _released("lxmert/config.json")},
    "layoutlmv3": {"default": _released("layoutlmv3/config.json")},
    "visual_bert": {"default": _released("visual_bert/config.json")},
    "bridgetower": {"default": _released("bridgetower/config.json")},
    "vilt": {"default": _released("vilt/config.json")},
    "groupvit": {"default": _released("groupvit/config.json")},
    "groupvit_text_model": {"default": _released("groupvit/config.json", "text_config")},
    "groupvit_vision_model": {"default": _released("groupvit/config.json", "vision_config")},
    "clipseg": {"default": _released("clipseg/config.json")},
    "clipseg_vision_model": {"default": _released("clipseg_vision_model/config.json")},
    "clipseg_text_model": {"default": _released("clipseg_text_model/config.json")},
    "siglip2": {"default": _released("siglip2/config.json")},
    "vit": {"default": _released("vit/config.json")},
    "vit-hybrid": {"default": _released("vit_hybrid/config.json")},
    "pvt": {"default": _released("pvt/config.json")},
    "pvt_v2": {"default": _released("pvt_v2/config.json")},
    "glpn": {"default": _released("glpn/config.json")},
    "segformer": {"default": _released("segformer/config.json")},
    "upernet": {"default": _released("upernet/config.json")},
    "rf_detr": {"default": _released("rf_detr/config.json")},
    "depth_anything": {"default": _released("depth_anything/config.json")},
    "dpt": {"default": _released("dpt/config.json")},
    "zoedepth": {"default": _released("zoedepth/config.json")},
    "ijepa": {"default": _released("ijepa/config.json")},
    "vit_msn": {"default": _released("vit_msn/config.json")},
    "vjepa2": {"default": _released("vjepa2/config.json")},
    "dinov2": {"default": _released("dinov2/config.json")},
    "dinov2_with_registers": {"default": _released("dinov2_with_registers/config.json")},
    "dinov3_vit": {"default": _released("dinov3_vit/config.json")},
    "dinov3_convnext": {"default": _released("dinov3_convnext/config.json")},
    "pp_ocrv5_server_rec": {"default": _released("pp_ocrv5_server_rec/config.json")},
    "qianfan_ocr": {"default": _released("qianfan_ocr/config.json")},
    "blip-2": {"flan-t5-xl": _released("blip2/flan_t5_xl_config.json")},
    "instructblip": {"default": _released("instructblip/flan_t5_xl_config.json")},
    "instructblipvideo": {"default": {
        **_released("instructblip/flan_t5_xl_config.json"),
        "overrides": {
            "model_type": "instructblipvideo",
            "architectures": ["InstructBlipVideoForConditionalGeneration"],
        },
    }},
    "minicpm_ocr": {"default": _released("minicpm_ocr/config.json")},
    "minicpmv4_7": {"default": _released("minicpmv4_7/config.json")},
    "idefics": {"default": _released("idefics/9b_instruct_config.json")},
    "wav2vec2-bert": {"adapter": {"overrides": {"add_adapter": True}}},
    "wav2vec2-conformer": {"rotary": {"overrides": {"position_embeddings_type": "rotary"}}},
    "t5": {"gated": {"overrides": {"feed_forward_proj": "gated-gelu", "tie_word_embeddings": False}}},
    "led": {"default": _released("led/base_16384_ms2_config.json")},
    "pegasus_x": {"default": _released("pegasus_x/base_config.json")},
    "video_llama_3": {"default": _released("video_llama_3/config.json")},
    "hyperclovax_vision_v2": {"default": _released("hyperclovax_vision_v2/config.json")},
    "deepseek_vl_hybrid": {"default": _released("deepseek_vl_hybrid/config.json")},
    "janus": {"default": _released("janus/config.json")},
    "longt5": {
        "local_gated": {"overrides": {"feed_forward_proj": "gated-gelu", "tie_word_embeddings": False}},
        "transient_global_gated": {"overrides": {
            "encoder_attention_type": "transient-global", "feed_forward_proj": "gated-gelu", "tie_word_embeddings": False,
        }},
    },
    "xlnet": {"default": {"overrides": {"attn_type": "uni"}}},
    "reformer": {"default": {"overrides": {"is_decoder": True, "local_num_chunks_after": 0, "lsh_num_chunks_after": 0}}},
    "xlm": {"default": {"overrides": {"causal": True}}},
    **{family: {"default": {"overrides": {"architectures": [arch]}}}
       for family, arch in json.loads((FIXTURE.parent / "standalone_decoder_architectures.json").read_text()).items()},
    **{family: {"default": {"overrides": {"is_decoder": True}}} for family in (
        "megatron-bert", "roberta-prelayernorm", "xlm-roberta-xl", "rembert", "roc_bert", "xmod",
        "bert", "bert-generation", "camembert", "data2vec-text", "electra", "ernie", "roberta", "roformer", "xlm-roberta",
    )},
    "big_bird": {"default": {"overrides": {"is_decoder": True, "attention_type": "original_full"}}},
    # Jev selects the complete decoder tree from its decision backbone. Its default
    # covers qwen3_5_text; the remaining supported task layouts have distinct owners.
    "jev": {
        kind: {"overrides": {"text_config": {"model_type": kind}}}
        for kind in ("gemma4", "gemma4_text", "llama", "qwen2", "qwen3_5", "qwen3_5_moe")
    },
    # Generic planner: the llm-awq GQA gate (`awq_scale_optimize_shape_dependent_modules`)
    # drops v_proj -> o_proj when v and o differ in shape; the default is MHA.
    "llama": {
        "gqa": {"overrides": {"num_key_value_heads": 8}},
        "yi_coder": _released("llama/checkpoint_inventory.json", "yi_coder", "config"),
    },
    # llama.py disables AWQ for these alias layouts.
    "longllama": {"released": _released("llama/checkpoint_inventory.json", "longllama", "config")},
    "stablelm_epoch": {"released": _released("llama/checkpoint_inventory.json", "stablelm_epoch", "config")},
    "cohere": {"qk_norm": {"overrides": {"use_qk_norm": True}}},
    "stablelm": {
        "qk_layernorm": {"overrides": {"qk_layernorm": True}},
        "parallel_residual": {"overrides": {"use_parallel_residual": True}},
    },
    # Post-layernorm residual disables the norm folds (bloom/chatglm/telechat2).
    "bloom": {"post_ln_residual": {"overrides": {"apply_residual_connection_post_layernorm": True}}},
    "clover_moe": {"default": {"overrides": {
        "vocab_size": 64, "hidden_size": 24, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "linear_key_head_dim": 4, "linear_value_head_dim": 6,
        "linear_conv_kernel_dim": 4, "full_attention_interval": 2,
        "num_experts": 5, "num_experts_per_tok": 2, "moe_intermediate_size": 12,
        "num_shared_experts": 1, "shared_expert_intermediate_size": 16,
        "block_size": 4, "max_position_embeddings": 32,
        "mask_token_id": 40, "pad_token_id": 0, "eos_token_id": 2,
        "bos_token_id": 1, "attention_backend": "eager", "dtype": "float32",
    }}},
    "chatglm": {
        "post_ln_residual": {"overrides": {"apply_residual_connection_post_layernorm": True}},
        "chatglm2_6b": _released("chatglm/checkpoint_contracts.json", "THUDM/chatglm2-6b", "config"),
        "chatglm3_6b": _released("chatglm/checkpoint_contracts.json", "THUDM/chatglm3-6b", "config"),
        "glm_4_9b_chat": _released("chatglm/checkpoint_contracts.json", "THUDM/glm-4-9b-chat", "config"),
    },
    "telechat": {"post_ln_residual": {"overrides": {"apply_residual_connection_post_layernorm": True}}},
    "nanbeige": {
        "depth_attention": {"overrides": {"enable_depth_attention": True}},
        "qk_layernorm": {"overrides": {"qk_layernorm": True}},
    },
    "ricursive": {"ffn_clamp": {"overrides": {"ffn_clamp_threshold": 20.0}}},
    "dbrx": {"clip_qkv": {"overrides": {"attn_config": {"clip_qkv": 8.0}}}},
    # rw.py selects the two-norm tree and drops ALiBi folds from the live config.
    "falcon": {
        "new_decoder_architecture": {"overrides": {"new_decoder_architecture": True, "num_kv_heads": 8}},
        "sequential_alibi": {"overrides": {"parallel_attn": False, "alibi": True, "multi_query": False}},
    },
    "refinedWeb": {"falcon_40b_instruct": _released("rw/checkpoint_inventory.json", "falcon-40b-instruct", "config")},
    "refinedWebModel": {
        "falcon_7b_instruct": _released("rw/checkpoint_inventory.json", "falcon-7b-instruct", "config"),
        "falcon_rw_1b": _released("rw/checkpoint_inventory.json", "falcon-rw-1b", "config"),
    },
    # MLA without q_lora (V2-Lite / Moonlight q_proj layout) and a dense prefix.
    "deepseek_v2": {"v2_lite": {"overrides": {"q_lora_rank": None, "first_k_dense_replace": 1}}},
    "deepseek_v3": {"q_proj": {"overrides": {"q_lora_rank": None}}},
    # Gemma 4 KV-shared layers, k_eq_v attention and the MoE block.
    "gemma4_text": {
        "kv_shared": {"overrides": {"num_kv_shared_layers": 4}},
        "k_eq_v": {"overrides": {"attention_k_eq_v": True}},
        # The tiny parity config enables the MoE block (with KV sharing).
        "parity_moe": _released("native_parity/gemma4.json", "config", "text_config"),
    },
    "gigachat3_5": {"default": {"overrides": {
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "moe_intermediate_size": 16,
        "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 4,
        "q_lora_rank": 16, "kv_lora_rank": 16, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8,
        "v_head_dim": 8, "n_routed_experts": 4, "n_shared_experts": 1,
        "num_experts_per_tok": 2, "n_group": 1, "topk_group": 1,
        "first_k_dense_replace": 1, "full_attention_layers": [1, 3],
        "max_position_embeddings": 128, "linear_num_key_heads": 2,
        "linear_num_value_heads": 4, "linear_key_head_dim": 4, "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4, "swiglu_limit": 10.0,
    }}},
    "gigachat4": {"default": {"overrides": {
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "moe_intermediate_size": 16,
        "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 4,
        "q_lora_rank": 16, "kv_lora_rank": 16, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8,
        "v_head_dim": 8, "n_routed_experts": 4, "n_shared_experts": 1,
        "num_experts_per_tok": 2, "n_group": 1, "topk_group": 1,
        "first_k_dense_replace": 1, "full_attention_layers": [1, 3],
        "index_n_heads": 2, "index_head_dim": 8, "index_topk": 4,
        "max_position_embeddings": 128, "linear_num_key_heads": 2,
        "linear_num_value_heads": 4, "linear_key_head_dim": 4, "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4, "swiglu_limit": 10.0,
    }}},
    "k2_horizon": {
        "k2_horizon_0_9b": _released("k2_horizon/checkpoint_layouts.json", 0, "config"),
        "mova_36b_a4b": _released("k2_horizon/checkpoint_layouts.json", 1, "config"),
        "k2_horizon_375b_a23b": _released("k2_horizon/checkpoint_layouts.json", 2, "config"),
    },
    "deci": {"released": _released("decilm/checkpoint_contracts.json", "deci", "config")},
    # Attention-head layouts the generic planner branches on (GQA v -> o width).
    "exaone": {"gqa": {"overrides": {"num_key_value_heads": 16}}},
    "minimax": {"mha": {"overrides": {"num_key_value_heads": 32}}},
    "hymba": {"released": _released("hymba/upstream_config.json")},
    "jet_nemotron": {"default": {"overrides": {
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 3,
        "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 64,
        "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 2,
        "layer_types": ["jet", "attn", "swa"],
        "efficient_attention_config": {
            "jet": {"mode": "chunk", "conv_size": 4, "dconv_generator_reduction": 4,
                    "dconv_implementation": "triton", "norm_eps": "1e-5",
                    "num_heads": 4, "head_dim": 8, "expand_v": 2.0},
            "swa": {"window_size": 4},
        },
    }}},
    "intern_s2_preview": {"released": _released("intern_s2_preview/upstream_config.json")},
    "lfm3_vl": {"released": _released("lfm3_vl/checkpoint_config.json")},
    "nemotron_h_puzzle": {"released": _released("nemotron_h_puzzle/checkpoint_config.json")},
    "nemotronh_nano_omni_reasoning_v3": {"released": _released("nemotron_omni/source_config.json")},
    "phi4mm": {"released": _released("phi4/released_config.json", "config")},
    "phi3small": {"default": {"overrides": {
        "vocab_size": 32, "hidden_size": 16, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "ff_intermediate_size": 12,
        "gegelu_pad_to_256": False, "max_position_embeddings": 32,
        "blocksparse_block_size": 4, "blocksparse_num_local_blocks": 2, "blocksparse_vert_stride": 3,
        "embedding_dropout_prob": 0.0, "attention_dropout_prob": 0.0, "ffn_dropout_prob": 0.0,
        "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
    }}},
    "raon1_mini": {"released": _released("raon1_mini/released_config.json")},
    "solar_open2": {
        "released": _released("solar_open2/released_config.json"),
        # tests/test_solar_open2_local_port.py::tiny_values with MHA attention: v_proj and o_proj widths match.
        "tiny_mha": {"overrides": {
            "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 8, "moe_intermediate_size": 16,
            "n_routed_experts": 4, "n_shared_experts": 1, "num_experts_per_tok": 2, "gqa_layers": [0],
            "max_position_embeddings": 128,
            "linear_attn_config": {"head_dim": 8, "num_heads": 4, "num_kv_heads": 4, "short_conv_kernel_size": 2},
        }},
    },
    # Step-3.5-Flash requires an explicit layer schedule; its constructor
    # defaults omit the hybrid layout, so the inventory builds a tiny schedule.
    "step3p5": {"default": {"overrides": {
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 5,
        "num_attention_heads": 4, "num_attention_groups": 2, "head_dim": 8, "moe_intermediate_size": 16,
        "moe_num_experts": 3, "moe_top_k": 2, "share_expert_dim": 16, "max_seq_len": 128,
        "max_position_embeddings": 128, "sliding_window": 4, "moe_layers_enum": "3,4",
        "num_nextn_predict_layers": 0,
        "layer_types": ["full_attention", "sliding_attention", "sliding_attention", "sliding_attention",
                        "full_attention"],
        "rope_theta": [5_000_000.0, 10_000.0, 10_000.0, 10_000.0, 5_000_000.0],
        "partial_rotary_factors": [0.5, 1.0, 1.0, 1.0, 0.5],
        "rope_scaling": {"rope_type": "llama3", "factor": 2.0, "original_max_position_embeddings": 131072,
                         "low_freq_factor": 1.0, "high_freq_factor": 32.0},
        "yarn_only_types": ["full_attention"],
        "attention_other_setting": {"num_attention_heads": 6, "num_attention_groups": 2, "head_dim": 8},
        "swiglu_limits": [0, 0, 0, 7, 7], "swiglu_limits_shared": [0, 0, 0, 0, 16],
        "use_rope_layers": [], "moe_router_scaling_factor": 3.0, "pad_token_id": 0, "eos_token_id": 2,
    }}},
    "step3p7": {"default": {
        "fixture": "fixtures/cleanroom/step3p7/config.json",
    }},
    "step5": {"default": {"overrides": _STEP5_TEXT_OVERRIDES}},
    "step5_vl": {"default": {"overrides": _STEP5_VL_OVERRIDES}},
    "step_robotics": {"default": {"overrides": {
        "image_token_id": 63,
        "text_config": {
            "vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 8, "rope_theta": 1_000_000.0, "bos_token_id": 1, "eos_token_id": 62,
        },
        "vision_config": {
            "width": 32, "layers": 2, "heads": 2, "image_size": 32, "patch_size": 4,
        },
    }}},
    # Types whose config class defaults do not describe a buildable checkpoint.
    "cohere_compass": {"parity": _released("native_parity/cohere_compass.json", "config")},
    "deepseek_ocr2": {"parity": _released("native_parity/deepseek_ocr2.json", "config")},
    "diffusion_gemma": {"parity": _released("native_parity/diffusion_gemma.json", "config")},
    "dots1": {"parity": _released("native_parity/dots1.json", "config")},
    "hunyuan_v1_dense": {"parity": _released("native_parity/hunyuan_v1_dense.json", "config")},
    "hunyuan_v1_moe": {"released": _released("hunyuan_v1_moe/released_config.json")},
    "hunyuan_vl": {"parity": _released("native_parity/hunyuan_vl.json", "config")},
    "kimi_k2": {"k25_text": {"fixture": "fixtures/kimi_k25/upstream_config.json", "key": ["text_config"]}},
    # kimi_k3 builds from its checkpoint config; its planner raises by design.
    "kimi_k3": {"released": _released("kimi_k3/checkpoint_config.json")},
    # Kimi-VL AWQ search is explicitly unqualified; build its tiny fixture geometry.
    "kimi_vl": {"default": {"fixture": "fixtures/cleanroom/kimi_vl/config.json"}},
    "iquest_q1": {"default": {"fixture": "fixtures/cleanroom/iquest_q1/config.json"}},
    "lfm2_moe": {"parity": _released("native_parity/lfm2_moe.json", "config")},
    # The eight pinned LLaDA2 audits reduce to these two layouts.
    "llada2_moe": {
        "mini": {**_released("llada2/checkpoint_audits.json", "mini", "config"), "overrides": {"llada_version": "2.0"}},
        "flash": {**_released("llada2/checkpoint_audits.json", "flash", "config"), "overrides": {"llada_version": "2.0"}},
    },
    # marin-32b-base (pinned in fixtures/ports/upstream.json) declares model_type qwen3.
    "marin": {"released": {"overrides": {
        "model_type": "qwen3", "vocab_size": 128256, "hidden_size": 5120, "intermediate_size": 27648,
        "num_hidden_layers": 64, "num_attention_heads": 40, "num_key_value_heads": 8, "head_dim": 128,
    }}},
    "minicpmv": {
        "v2": _released("minicpmv/release_inventory.json", "MiniCPM-V-2", "config"),
        "v2_5": _released("minicpmv/release_inventory.json", "MiniCPM-Llama3-V-2_5", "config"),
        "v4_5": _released("minicpmv/release_inventory.json", "MiniCPM-V-4_5", "config"),
    },
    "minicpm_sala": {
        "default": {"overrides": {
            "vocab_size": 64, "hidden_size": 64, "intermediate_size": 96,
            "num_hidden_layers": 2, "num_attention_heads": 8, "num_key_value_heads": 2,
            "head_dim": 8, "lightning_nh": 8, "lightning_nkv": 8,
            "lightning_head_dim": 8, "max_position_embeddings": 128,
            "mixer_types": ["minicpm4", "lightning-attn"],
            "attn_use_rope": False, "attn_use_output_gate": True,
            "qk_norm": True, "use_output_norm": True, "use_output_gate": True,
            "tie_word_embeddings": False, "pad_token_id": 0,
            "scale_depth": 1.4, "scale_emb": 12, "dim_model_base": 8,
        }},
        "sparse": {"overrides": {
            "vocab_size": 64, "hidden_size": 64, "intermediate_size": 96,
            "num_hidden_layers": 2, "num_attention_heads": 8, "num_key_value_heads": 2,
            "head_dim": 8, "lightning_nh": 8, "lightning_nkv": 8,
            "lightning_head_dim": 8, "max_position_embeddings": 128,
            "mixer_types": ["minicpm4", "lightning-attn"],
            "attn_use_rope": False, "attn_use_output_gate": True,
            "qk_norm": True, "use_output_norm": True, "use_output_gate": True,
            "tie_word_embeddings": False, "pad_token_id": 0,
            "scale_depth": 1.4, "scale_emb": 12, "dim_model_base": 8,
            "sparse_config": {
                "kernel_size": 4, "kernel_stride": 2, "block_size": 4,
                "window_size": 4, "topk": 3, "dense_len": 8,
            },
        }},
    },
    # Nemotron-Ultra-253B: one block per distinct (n_heads_in_group, ffn_mult) of the
    # released 162-layer schedule (tests/module_tree/test_decilm_local_port.py), plus
    # every attention/FFN replacement kind.
    "nemotron-nas": {
        "ultra_253b_blocks": {
            **_released("decilm/checkpoint_contracts.json", "nemotron-nas", "config"),
            "overrides": {"num_hidden_layers": 16, "block_configs": [
                {"attention": {"no_op": not group, "n_heads_in_group": group or None},
                 "ffn": {"no_op": not mult, "ffn_mult": mult or None}}
                for group, mult in (
                    (16, .4875), (16, .975), (16, 1.4625), (16, 1.95), (0, 0), (16, 4.875), (16, 2.4375), (0, 1.95),
                    (0, 4.875), (16, 3.4125), (16, 2.925), (0, 2.4375), (0, 36.5625), (0, 39.0), (0, 31.40625),
                    (0, 27.5625),
                )
            ]},
        },
        "nas_layouts": {"overrides": {
            "vocab_size": 32, "hidden_size": 32, "num_hidden_layers": 10, "num_attention_heads": 4,
            "max_position_embeddings": 32, "rms_norm_eps": 1e-5, "block_configs": [
                {"attention": attn, "ffn": ffn}
                for attn in ({"n_heads_in_group": 1}, {"replace_with_linear": True}, {"no_op": True})
                for ffn in ({"ffn_mult": 2.0}, {"replace_with_linear": True}, {"no_op": True})
            ] + [{"attention": {"n_heads_in_group": 2}, "ffn": {"ffn_mult": 2.0}}],
        }},
    },
    "paddleocr_vl": {"default": {"fixture": "fixtures/cleanroom/paddleocr_vl/config.json"}},
    "qwen3_omni_moe": {"no_audio": {"overrides": {"enable_audio_output": False}}},
    "sdar": {"default": {"overrides": {
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 48,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 8, "max_position_embeddings": 32, "pad_token_id": 0,
    }}},
    "qwen4_exp_text": {"parity": _released("native_parity/qwen4_exp.json", "config")},
    # tests/test_qwen4_exp_support.py builds the outer model from this tiny config.
    "qwen4_exp": {"tiny": {"overrides": {
        "text_config": {
            "vocab_size": 64, "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
            "num_key_value_heads": 2, "head_dim": 8, "moe_intermediate_size": 16, "shared_expert_intermediate_size": 16,
            "num_experts": 3, "num_experts_per_tok": 2, "max_position_embeddings": 32,
            "layer_types": ["qwen_sparse_attention", "linear_attention"], "linear_num_key_heads": 2,
            "linear_num_value_heads": 4, "linear_key_head_dim": 8, "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 2, "hc_count": 2, "hc_lowrank": 8, "ple_layer_ids": [2], "ple_embed_dim": 16,
            "ple_conv_kernel_size": 2, "ngram_size": 3, "heads_per_ngram": 2, "ngram_vocab_size_base": 32,
            "make_ngram_vocab_size_divisible_by": 2, "split_ngram_parts": 2, "indexer_n_heads": 2,
            "indexer_kv_heads": 1, "indexer_head_dim": 8, "indexer_budget": 8, "indexer_compress_ratio": 2,
            "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
        },
        "vision_config": {
            "depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 4, "in_channels": 3,
            "patch_size": 2, "spatial_merge_size": 1, "temporal_patch_size": 1, "out_hidden_size": 32,
            "num_position_embeddings": 16,
        },
        "image_token_id": 60, "video_token_id": 61, "vision_start_token_id": 62, "vision_end_token_id": 63,
    }}},
    # The released full-size layout of tests/test_sensenova_loop_local_port.py.
    "sensenova_loop": {"released": {"overrides": {
        "text_config": {
            "vocab_size": 248320, "hidden_size": 4096, "intermediate_size": 12288, "num_hidden_layers": 32,
            "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 256,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 8,
            "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_key_head_dim": 128,
            "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "mtp_num_hidden_layers": 1,
            "attn_output_gate": True, "pad_token_id": 0, "eos_token_id": 3,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                                "mrope_section": [0, 0, 1], "mrope_interleaved": True},
        },
        "vision_config": {
            "depth": 27, "hidden_size": 1152, "intermediate_size": 4304, "num_heads": 16, "out_hidden_size": 4096,
            "patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2, "num_position_embeddings": 2304,
            "deepstack_visual_indexes": [],
        },
        "image_token_id": 60, "video_token_id": 61, "vision_start_token_id": 62, "vision_end_token_id": 63,
        "loop_settings": {"counts": [2], "end": 28, "eval_count": 2, "start": 4},
        "mhc": {"end": 28, "fixed_identity": False, "iterations": 20, "pre_scale": 1.0, "start": 4, "streams": 2},
    }}},
    "interns2_mobius": {"default": {"overrides": {
        "text_config": {
            "vocab_size": 80, "hidden_size": 32, "num_hidden_layers": 5,
            "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
            "linear_num_key_heads": 1, "linear_num_value_heads": 2,
            "linear_key_head_dim": 8, "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4, "num_experts": 6,
            "num_experts_per_tok": 2, "num_blocks": 2,
            "moe_intermediate_size": 12, "shared_expert_intermediate_size": 16,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention",
                            "full_attention", "linear_attention"],
            "max_position_embeddings": 128,
        },
        "vision_config": {
            "depth": 2, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2,
            "in_channels": 3, "patch_size": 2, "spatial_merge_size": 2,
            "temporal_patch_size": 2, "out_hidden_size": 32, "num_position_embeddings": 16,
        },
        "image_token_id": 71, "video_token_id": 72, "vision_start_token_id": 73, "vision_end_token_id": 74,
    }}},
}

# Model types that cannot be built from any config the repository carries.
UNBUILDABLE: dict[str, str] = {
    "deepseek_v41": "DeepSeekV41FlashQModel needs a text_config checkpoint (none vendored) and rejects METHOD.AWQ",
    "ernie5_5_moe": "Ernie5_5QModel rejects METHOD.AWQ and has no AWQ fold plan",
    "mistral_large4": "MistralLarge4QModel rejects METHOD.AWQ; plain quantization only",
}


def _variants_for(model_type: str) -> dict[str, dict]:
    variants = dict(CONFIG_VARIANTS.get(model_type, {}))
    if model_type in UNBUILDABLE:
        return {}
    variants.setdefault("default", {})
    return dict(sorted(variants.items(), key=lambda item: (item[0] != "default", item[0])))


def _payload(model_type: str, spec: dict) -> dict:
    payload: dict = {}
    fixture = spec.get("fixture")
    if fixture:
        payload = json.loads((TESTS_DIR / fixture).read_text(encoding="utf-8"))
        for key in spec.get("key", ()):
            payload = payload[key]
        payload = dict(payload)
    payload.update(spec.get("overrides", {}))
    payload.setdefault("model_type", model_type)
    return payload


def build_wrapper(model_type: str, spec: dict):
    """Build ``model_type`` on meta and return ``(wrapper, model)``."""

    import torch
    from torch import nn

    from gptqmodel.models.auto import MODEL_MAP
    from gptqmodel.models.loader import _call_before_model_load, _convert_model_with_defuser
    from gptqmodel.models.module_plan import ModulePlan
    from gptqmodel.quantization.config import METHOD
    from gptqmodel.utils.loading import build_shell_model

    definition = MODEL_MAP[model_type]
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "config.json").write_text(json.dumps(_payload(model_type, spec)), encoding="utf-8")
        config = definition.loader.load_config(tmp)
        _call_before_model_load(definition, model_local_path=tmp, load_quantized_model=False)
    model = build_shell_model(definition.loader, config=config, _fast_init=True)
    _convert_model_with_defuser(definition, model, cleanup_original=False)
    tree = definition._resolve_effective_module_tree(model, SimpleNamespace(method=METHOD.AWQ))
    wrapper = definition.__new__(definition)
    nn.Module.__init__(wrapper)
    wrapper.__dict__["model"] = model
    wrapper.__dict__["effective_module_tree"] = tree
    wrapper.__dict__["module_tree"] = tree
    wrapper.__dict__["_module_plan"] = ModulePlan.from_tree(tree)
    wrapper.__dict__["quantize_config"] = SimpleNamespace(method=METHOD.AWQ, device=torch.device("cpu"))
    wrapper.__dict__["model_local_path"] = None
    # No processor/tokenizer is loaded: the inventory only needs the decoder.
    wrapper.__dict__["require_load_processor"] = False
    wrapper.__dict__["model"] = wrapper.after_model_load(model, load_quantized_model=False)
    return wrapper, wrapper.model


def decoder_layers(wrapper, model):
    """Yield ``(layers_path, index, layer)`` for every decoder layer AWQ visits."""

    from gptqmodel.utils.model import get_layers_with_prefixes

    layers, names = get_layers_with_prefixes(model, wrapper.extract_layers_node())
    for layer, name in zip(layers, names):
        path, _, index = name.rpartition(".")
        yield path, int(index), layer


def _in_features(module):
    weight = getattr(module, "weight", None)
    if weight is None or getattr(weight, "ndim", 0) != 2:
        return None
    return int(weight.shape[0] if type(module).__name__ == "Conv1D" else weight.shape[1])


def quantized_paths(plan, layer):
    """Concrete layer-relative paths of every declared quantized 2-D module."""

    paths = []
    modules = dict(layer.named_modules())
    for spec in plan.specs:
        if not spec.quantize:
            continue
        if spec.is_expert_placeholder:
            pattern = spec.pattern
            candidates = [name for name in modules if pattern.match(name)]
        else:
            candidates = [spec.template] if spec.template in modules else []
        for name in candidates:
            if _in_features(modules[name]) is not None and name not in paths:
                paths.append(name)
    return paths


def synthesize_features(wrapper, model, layers_path, index, layer):
    """Meta ``input_feat`` shaped like ``AWQProcessor._layer_input_features``.

    Every quantized 2-D module the looper would register gets ``[4, in]``.
    A layer-level MoE root that ``preprocess`` seeds gets ``[4, hidden]`` when
    the layer owns routed experts (``stage_subset`` registers the root capture
    hook) and an empty tensor otherwise (#4903).
    """

    import torch

    plan = wrapper.module_plan()
    modules = dict(layer.named_modules())
    qcfg = wrapper.quantize_config
    features = {}
    for name in quantized_paths(plan, layer):
        full_name = f"{layers_path}.{index}.{name}"
        if not wrapper.should_quantize_module(model, full_name, modules[name], qcfg):
            continue
        features[name] = torch.empty(4, _in_features(modules[name]), device="meta")
    seeded = {name.split(".", 1)[0] for name in features}
    for spec in plan.moe_roots():
        root = spec.template
        if root not in seeded or root not in modules:
            continue
        policy = wrapper.awq_input_feature_aggregation(root)
        if not policy or not policy.get("capture_root", False):
            continue
        owned = [name for name in features if name.startswith(f"{root}.")]
        if any(plan.is_expert(name) for name in owned):
            width = next(_in_features(modules[name]) for name in owned)
            features[root] = torch.empty(4, width, device="meta")
        else:
            features[root] = torch.empty(0)
    return features


def _name(layer, module):
    from gptqmodel.quantization.awq.utils.module import get_op_name

    if module is None:
        return None
    if module is layer:
        return ""
    try:
        return get_op_name(layer, module)
    except ValueError:
        return f"<foreign {type(module).__name__}>"


def _outcome(layer, node, verdict, input_feat):
    """Structural outcome of one group, in ``_quantize_layer`` order."""

    from gptqmodel.quantization.awq.fold_rules import DROP, OK, check_replay
    from gptqmodel.quantization.awq.quantize.scale import is_foldable_source

    if verdict.kind == DROP:
        return "drop:width"
    layers = list(node.get("layers") or [])
    search = node.get("_awq_search_layers")
    search_names = [_name(layer, member) for member in (search if search is not None else layers)]
    if any(name not in input_feat for name in search_names):
        return "drop:missing-feature"
    searched = list(search) if search is not None else layers
    module2inspect = node.get("module2inspect")
    if module2inspect is None:
        if len(searched) != 1:
            return "raise:assert"
        module2inspect = searched[0]
    replay, _ = check_replay(
        layer,
        node.get("prev_op"),
        searched,
        node.get("inp"),
        module2inspect,
        node.get("_scale_consumers"),
        fold_layers=layers,
        span_roots=bool(node.get("_awq_allow_outside_fold", False)),
    )
    if replay.kind != OK:
        return f"fallback:{replay.reason}"
    if not is_foldable_source(node.get("prev_op")):
        return "applyskip"
    return "ok"


# Node keys ``AWQProcessor._quantize_layer`` reads; any other key reaches
# ``_search_best_scale`` as a keyword argument and is recorded as ``keys``.
_NODE_KEYS = {
    "prev_op", "layers", "inp", "kwargs", "module2inspect", "_input_feature_name", "_scale_consumers",
    "_awq_search_layers", "_awq_allow_outside_fold", "_awq_allow_partial_replay",
}
# Per-feature kwargs marker: a group's ``kwargs`` names the feature whose
# captured kwargs it replays with.
_FEATURE_KWARG = "_awq_inventory_feature"


def _tensor_name(input_feat, tensor):
    """The ``input_feat`` key holding ``tensor`` (by identity), else a shape summary."""

    for name, feature in input_feat.items():
        if feature is tensor:
            return name
    return None if tensor is None else f"<tensor {list(getattr(tensor, 'shape', ()))}>"


def _kwargs_summary(node):
    """Which feature's kwargs a group replays with, plus any key a definition added."""

    if "kwargs" not in node:
        return "<absent>"
    kwargs = node["kwargs"]
    if not isinstance(kwargs, dict):
        return None if kwargs is None else f"<{type(kwargs).__name__}>"
    extra = sorted(str(key) for key in kwargs if key != _FEATURE_KWARG)
    feature = kwargs.get(_FEATURE_KWARG)
    return {"feature": feature, "keys": extra} if extra else feature


def layer_plan(wrapper, layer, input_feat):
    """Normalized current fold plan of one decoder layer.

    Every node field the processor consumes is recorded. Fields that hold
    objects are recorded by identity: modules by layer-relative name, ``inp``
    by the ``input_feat`` key it is, and ``kwargs`` by the feature whose
    per-feature kwargs it carries (the planner receives one marker entry per
    feature). ``inp`` and ``kwargs`` are written only when they are not the
    group's ``feature``; ``keys`` lists node keys the processor does not
    name, ``span_roots``/``partial_replay`` are written when set.
    """

    from gptqmodel.quantization.awq.fold_rules import RAISE, check_layer

    module_kwargs = {"_awq_feature_kwargs": {name: {_FEATURE_KWARG: name} for name in input_feat}}
    try:
        nodes = wrapper.awq_get_modules_for_scaling(layer, input_feat, module_kwargs)
    except Exception as exc:  # noqa: BLE001 - the inventory records the abort
        return {"raise": f"{type(exc).__name__}: {exc}"[:240], "groups": []}
    groups = []
    for node in nodes:
        search = node.get("_awq_search_layers")
        feature = node.get("_input_feature_name")
        group = {
            "source": _name(layer, node.get("prev_op")),
            "targets": [_name(layer, member) for member in node.get("layers") or []],
        }
        if node.get("_scale_consumers"):
            group["consumers"] = list(node["_scale_consumers"])
        group["boundary"] = _name(layer, node.get("module2inspect"))
        group["feature"] = feature
        if search is not None:
            group["search"] = [_name(layer, member) for member in search]
        if node.get("_awq_allow_outside_fold"):
            group["span_roots"] = True
        if node.get("_awq_allow_partial_replay"):
            group["partial_replay"] = True
        inp = _tensor_name(input_feat, node.get("inp"))
        if inp != feature:
            group["inp"] = inp
        kwargs = _kwargs_summary(node)
        if kwargs != feature:
            group["kwargs"] = kwargs
        extra = sorted(set(node) - _NODE_KEYS)
        if extra:
            group["keys"] = extra
        groups.append(group)
    plan = {"groups": groups}
    verdicts = check_layer(layer, nodes)
    if verdicts and verdicts[0].kind == RAISE:
        plan["raise"] = f"_AWQScaleGroupError: {verdicts[0].reason}"
        return plan
    for group, node, verdict in zip(groups, nodes, verdicts):
        group["status"] = _outcome(layer, node, verdict, input_feat)
    return plan


# ---------------------------------------------------------------------------
# Compaction: routed experts are written once as `#` rows with an index range.

def _expert_template(value, containers):
    """Return ``(template, index)`` when ``value`` names one routed expert."""

    if not isinstance(value, str):
        return None
    for container in containers:
        prefix = f"{container}."
        if value.startswith(prefix):
            head, _, tail = value[len(prefix):].partition(".")
            if head.isdigit():
                return f"{prefix}#" + (f".{tail}" if tail else ""), int(head)
    return None


def _template_of(item, containers):
    """Replace one shared expert index in a string or group; ``None`` if absent/mixed."""

    if isinstance(item, str):
        return _expert_template(item, containers)
    if isinstance(item, dict):
        index = None
        templated = {}
        for key, value in item.items():
            values = value if isinstance(value, list) else [value]
            out = []
            for entry in values:
                hit = _expert_template(entry, containers)
                if hit is None:
                    out.append(entry)
                    continue
                if index is not None and hit[1] != index:
                    return None
                index = hit[1]
                out.append(hit[0])
            templated[key] = out if isinstance(value, list) else out[0]
        if index is None:
            return None
        return templated, index
    return None


def compact(items, containers):
    """Collapse runs ``T1(i)..Tk(i)`` for consecutive ``i`` into ``{"#": [a, b], "each": [...]}``."""

    out = []
    position = 0
    while position < len(items):
        first = _template_of(items[position], containers)
        if first is None:
            item = items[position]
            out.append(compact_group(item, containers) if isinstance(item, dict) else item)
            position += 1
            continue
        start = first[1]
        period = []
        cursor = position
        while cursor < len(items):
            hit = _template_of(items[cursor], containers)
            if hit is None or hit[1] != start:
                break
            period.append(hit[0])
            cursor += 1
        rounds = 1
        while True:
            chunk = items[cursor:cursor + len(period)]
            hits = [_template_of(entry, containers) for entry in chunk]
            if len(chunk) != len(period) or any(
                hit is None or hit[1] != start + rounds or hit[0] != template
                for hit, template in zip(hits, period)
            ):
                break
            cursor += len(period)
            rounds += 1
        period = [compact_group(entry, containers) if isinstance(entry, dict) else entry for entry in period]
        out.append({"#": [start, start + rounds - 1], "each": period})
        position = cursor
    return out


def expand(items):
    """Inverse of ``compact``: concrete strings and groups in order."""

    out = []
    for item in items:
        if isinstance(item, dict) and "#" in item:
            start, stop = item["#"]
            for index in range(start, stop + 1):
                for entry in item["each"]:
                    out.append(_substitute(entry, index))
        elif isinstance(item, dict):
            out.append({key: expand(value) if key in _LIST_KEYS else value for key, value in item.items()})
        else:
            out.append(item)
    return out


def _substitute(entry, index):
    if isinstance(entry, str):
        return entry.replace(".#", f".{index}", 1)
    return {
        key: expand([_substitute(value, index) for value in values])
        if key in _LIST_KEYS
        else (_substitute(values, index) if isinstance(values, str) else values)
        for key, values in entry.items()
    }


_LIST_KEYS = ("targets", "consumers", "search")


def compact_group(group, containers):
    return {
        key: compact(value, containers) if key in ("targets", "consumers", "search") else value
        for key, value in group.items()
    }


def _ranges(indices):
    spans = []
    for index in indices:
        if spans and spans[-1][1] == index - 1:
            spans[-1][1] = index
        else:
            spans.append([index, index])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)


def variant_inventory(model_type: str, spec: dict):
    """Fold plan of every distinct decoder layer variant of one config variant."""

    wrapper, model = build_wrapper(model_type, spec)
    plan = wrapper.module_plan()
    containers = sorted(
        {container.split(".#")[0] for container in plan.expert_containers()},
        key=len,
        reverse=True,
    )
    by_path: dict[str, list] = {}
    for layers_path, index, layer in decoder_layers(wrapper, model):
        full_name = f"{layers_path}.{index}"
        if not wrapper.should_quantize_layer(layer, full_name, index, wrapper.quantize_config):
            entry = {"skip": "should_quantize_layer"}
        else:
            input_feat = synthesize_features(wrapper, model, layers_path, index, layer)
            entry = layer_plan(wrapper, layer, input_feat)
            entry["groups"] = compact(entry["groups"], containers)
        rows = by_path.setdefault(layers_path, [])
        for row in rows:
            if row["plan"] == entry:
                row["indices"].append(index)
                break
        else:
            rows.append({"indices": [index], "plan": entry})
    return {
        path: [{"layers": _ranges(row["indices"]), **row["plan"]} for row in rows]
        for path, rows in by_path.items()
    }


@contextlib.contextmanager
def _quiet():
    logging.disable(logging.CRITICAL)
    sink = io.StringIO()
    try:
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            yield
    finally:
        logging.disable(logging.NOTSET)


def model_inventory(model_type: str):
    """``{variant: {"spec": ..., "layers": {...}} | {"error": ...}}`` for one type."""

    result = {}
    for variant, spec in _variants_for(model_type).items():
        entry = {"spec": spec} if spec else {}
        try:
            entry["layers"] = variant_inventory(model_type, spec)
        except Exception as exc:  # noqa: BLE001 - recorded as an uncovered variant
            entry["error"] = f"{type(exc).__name__}: {exc}"[:240]
        result[variant] = entry
    return result


_MARKER = "@@awq-fold-inventory@@"


def _one(model_type: str):
    """Child-process entry: print one type's inventory as JSON on stdout."""

    import warnings

    warnings.filterwarnings("ignore")
    with _quiet():
        inventory = model_inventory(model_type)
    sys.stdout.write("\n" + _MARKER + json.dumps(inventory) + "\n")


def generate(types, workers: int):
    """Run every type in its own interpreter: definitions patch module globals."""

    import subprocess
    from concurrent.futures import ThreadPoolExecutor

    def run(model_type):
        started = time.time()
        proc = subprocess.run(
            [sys.executable, "-P", __file__, "--one", model_type],
            capture_output=True,
            text=True,
            env={**os.environ, "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""},
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"{model_type}: inventory worker failed\n{proc.stderr[-2000:]}")
        payload = next(line for line in proc.stdout.splitlines() if line.startswith(_MARKER))
        return model_type, json.loads(payload[len(_MARKER):]), time.time() - started

    out = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for model_type, inventory, seconds in pool.map(run, types):
            out[model_type] = inventory
            errors = [v for v, entry in inventory.items() if "error" in entry]
            print(f"{model_type:28s} {seconds:6.1f}s variants={len(inventory)} errors={errors}", file=sys.stderr)
    return out


def dumps(inventory) -> str:
    """Deterministic JSON with one layer variant per line."""

    lines = ["{"]
    types = sorted(inventory)
    for t_index, model_type in enumerate(types):
        lines.append(f"  {json.dumps(model_type)}: {{")
        variants = inventory[model_type]
        for v_index, (variant, entry) in enumerate(variants.items()):
            lines.append(f"    {json.dumps(variant)}: {{")
            parts = []
            if "spec" in entry:
                parts.append(f"      \"spec\": {json.dumps(entry['spec'], sort_keys=True)}")
            if "error" in entry:
                parts.append(f"      \"error\": {json.dumps(entry['error'])}")
            if "layers" in entry:
                body = []
                for path, rows in entry["layers"].items():
                    rendered = ",\n".join(f"        {json.dumps(row)}" for row in rows)
                    body.append(f"        {json.dumps(path)}: [\n{rendered}\n        ]")
                parts.append("      \"layers\": {\n" + ",\n".join(body) + "\n      }")
            lines.append(",\n".join(parts))
            lines.append("    }" + ("," if v_index < len(variants) - 1 else ""))
        lines.append("  }" + ("," if t_index < len(types) - 1 else ""))
    lines.append("}")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="regenerate the committed fixture")
    mode.add_argument("--check", action="store_true", help="compare a fresh run with the fixture")
    mode.add_argument("--one", metavar="MODEL_TYPE", help=argparse.SUPPRESS)
    parser.add_argument("--types", default="", help="comma-separated model types (default: all)")
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    args = parser.parse_args(argv)

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if args.one:
        _one(args.one)
        return 0
    from gptqmodel.models.auto import MODEL_MAP

    types = [t for t in args.types.split(",") if t] or sorted(MODEL_MAP)
    fresh = generate(types, args.workers)
    committed = json.loads(FIXTURE.read_text(encoding="utf-8")) if FIXTURE.exists() else {}
    if args.write:
        merged = {**committed, **json.loads(dumps(fresh))} if args.types else json.loads(dumps(fresh))
        merged = {key: merged[key] for key in sorted(merged) if key in MODEL_MAP}
        FIXTURE.write_text(dumps(merged), encoding="utf-8")
        print(f"wrote {FIXTURE} ({len(merged)} model types)", file=sys.stderr)
        return 0
    changed = [t for t in types if json.loads(dumps({t: fresh[t]}))[t] != committed.get(t)]
    print("changed:", changed or "none", file=sys.stderr)
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
