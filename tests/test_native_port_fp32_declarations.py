# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native ports keep their fp32 dtype policy after the #6840 rewrite.

The checkpoint loader restores the tensors a model declares in
``_keep_in_fp32_modules_strict`` (issue #5151) and resolves the fp16-only
``_keep_in_fp32_modules`` list through the same matcher. #6840 replaced the
per-family port classes with shared components and dropped those declarations
from the rewritten classes, so half-precision loads narrowed router weights,
score-correction biases and state-space parameters (issue #6973).

Each case names the class that owns the declaration and the runtime tensor
patterns it must resolve through inheritance. ``test_half_load_restores_...``
in ``test_nemotron_h_local_port.py`` exercises the loader behaviour on a real
checkpoint; this test guards the declarations themselves.
"""

import importlib

import pytest


CASES = [
    ("afmoe", "modeling_afmoe", "AfmoePreTrainedModel", ["expert_bias"], []),
    (
        "axk2", "modeling_axk2", "AXK2PreTrainedModel",
        ["e_score_correction_bias", "router.weight"], ["indexer.weights_proj"],
    ),
    (
        "bailing_hybrid", "modeling_bailing_hybrid", "BailingHybridPreTrainedModel",
        ["e_score_correction_bias", "router.weight", "conv1d", "dt_bias", "A_log"], [],
    ),
    ("deepseek_ocr2", "modeling_deepseek_ocr2", "DeepseekOcr2TextPreTrainedModel", ["router.weight"], []),
    ("deepseek_v2", "modeling_deepseek_v2", "DeepseekV2PreTrainedModel", ["router.weight"], []),
    (
        "deepseek_v3", "modeling_deepseek_v3", "DeepseekV3PreTrainedModel",
        ["e_score_correction_bias", "router.weight"], [],
    ),
    (
        "deepseek_v32", "modeling_deepseek_v32", "DeepseekV32PreTrainedModel",
        ["e_score_correction_bias", "router.weight"], [],
    ),
    (
        "dots1", "modeling_dots1", "Dots1PreTrainedModel",
        ["e_score_correction_bias", "router.weight"], [],
    ),
    (
        "dots3_note", "modeling_dots3_note", "Dots3NotePreTrainedModel",
        ["e_score_correction_bias", "router.weight"], [],
    ),
    (
        "ernie4_5_vl_moe", "modeling_ernie4_5_vl_moe", "Ernie4_5_VLMoeForConditionalGeneration",
        ["router.weight", "e_score_correction_bias"], [],
    ),
    ("flint", "modeling_flint", "FlintPreTrainedModel", ["router.weight", "sinks"], []),
    (
        "glm4v_moe", "modeling_glm4v_moe", "Glm4vMoeForConditionalGeneration",
        ["e_score_correction_bias", "router.weight"], [],
    ),
    (
        "glm_moe_dsa", "modeling_glm_moe_dsa", "GlmMoeDsaPreTrainedModel",
        ["e_score_correction_bias", "router.weight"], [],
    ),
    (
        "glm5_next", "modeling_glm5_next", "Glm5NextPreTrainedModel",
        [
            "e_score_correction_bias",
            "router.weight",
            "conv1d",
            "dt_bias",
            "A_log",
            "attn_hc.base",
            "attn_hc.scale",
            "ffn_hc.base",
            "ffn_hc.scale",
        ],
        [],
    ),
    (
        "hy_v3", "modeling_hy_v3", "HYV3PreTrainedModel",
        ["e_score_correction_bias", "router.weight"], [],
    ),
    (
        "inkling", "modeling_inkling", "InklingPreTrainedModel",
        ["attn_sconv", "mlp_sconv", "k_sconv", "v_sconv", "e_score_correction_bias", "router.global_scale"], [],
    ),
    (
        "mimo_v2_flash", "modeling_mimo_v2_flash", "MiMoV2FlashPreTrainedModel",
        ["e_score_correction_bias", "router.weight"], [],
    ),
    (
        "nemotron_h", "modeling_nemotron_h", "NemotronHForCausalLM",
        ["e_score_correction_bias", "router.weight"], [],
    ),
    (
        "qwen2_5_omni", "modeling_qwen2_5_omni", "Qwen2_5OmniForConditionalGeneration",
        ["token2wav"], [],
    ),
    (
        "solar_open", "modeling_solar_open", "SolarOpenPreTrainedModel",
        ["e_score_correction_bias", "router.weight"], [],
    ),
    (
        "unlimited_ocr", "modeling_unlimited_ocr", "UnlimitedOcrTextPreTrainedModel",
        ["router.weight"], [],
    ),
    ("zamba", "modeling_zamba", "ZambaPreTrainedModel", ["A_log"], []),
]


@pytest.mark.parametrize(
    "package,module_name,class_name,strict,non_strict",
    CASES,
    ids=[case[0] for case in CASES],
)
def test_native_port_declares_its_fp32_tensors(package, module_name, class_name, strict, non_strict):
    module = importlib.import_module(f"gptqmodel.models.ports.native.{package}.{module_name}")
    model_class = getattr(module, class_name)

    resolved_strict = set(getattr(model_class, "_keep_in_fp32_modules_strict", None) or ())
    resolved_non_strict = set(getattr(model_class, "_keep_in_fp32_modules", None) or ())

    assert set(strict) <= resolved_strict, (class_name, strict, resolved_strict)
    assert set(non_strict) <= resolved_non_strict, (class_name, non_strict, resolved_non_strict)
    assert resolved_strict or resolved_non_strict


def _axk2_model():
    from gptqmodel.models.ports.native.axk2.configuration_axk2 import AXK2Config
    from gptqmodel.models.ports.native.axk2.modeling_axk2 import AXK2ForCausalLM

    return AXK2ForCausalLM(
        AXK2Config(
            vocab_size=96,
            hidden_size=64,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            mlp_layer_types=["dense", "sparse"],
            q_lora_rank=32,
            kv_lora_rank=32,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=16,
            index_head_dim=16,
            index_n_heads=4,
            index_topk=3,
            gated_norm_rank=8,
            rms_norm_eps=3e-5,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            n_group=2,
            topk_group=1,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    )


def _glm_moe_dsa_model():
    from gptqmodel.models.ports.native.glm_moe_dsa.configuration_glm_moe_dsa import GlmMoeDsaConfig
    from gptqmodel.models.ports.native.glm_moe_dsa.modeling_glm_moe_dsa import GlmMoeDsaForCausalLM

    return GlmMoeDsaForCausalLM(
        GlmMoeDsaConfig(
            num_hidden_layers=4,
            hidden_size=64,
            intermediate_size=128,
            moe_intermediate_size=32,
            num_attention_heads=4,
            num_key_value_heads=4,
            q_lora_rank=16,
            kv_lora_rank=8,
            qk_rope_head_dim=8,
            qk_nope_head_dim=8,
            v_head_dim=16,
            index_head_dim=8,
            index_n_heads=2,
            index_topk=16,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            vocab_size=128,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
    )


def _hy_v3_model():
    from gptqmodel.models.ports.native.hy_v3.configuration_hy_v3 import HYV3Config
    from gptqmodel.models.ports.native.hy_v3.modeling_hy_v3 import HYV3ForCausalLM

    return HYV3ForCausalLM(
        HYV3Config(
            vocab_size=96,
            hidden_size=64,
            intermediate_size=96,
            moe_intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            num_experts=4,
            num_experts_per_tok=2,
            num_shared_experts=1,
            pad_token_id=0,
            bos_token_id=1,
            eos_token_id=2,
        )
    )


def _glm5_next_text_model():
    from gptqmodel.models.ports.native.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    from gptqmodel.models.ports.native.glm5_next.modeling_glm5_next import Glm5NextTextModel

    return Glm5NextTextModel(
        Glm5NextTextConfig(
            vocab_size=96,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=16,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_hidden_layers=45,
            pad_token_id=0,
            n_routed_experts=2,
            n_shared_experts=1,
            num_experts_per_tok=1,
            q_lora_rank=16,
            kv_lora_rank=8,
            qk_nope_head_dim=8,
            qk_rope_head_dim=0,
            v_head_dim=8,
            index_topk=4,
            index_kpool=2,
            index_head_dim=8,
            index_n_heads=2,
            linear_head_dim=8,
            linear_num_heads=2,
            hc_mult=2,
            hc_sinkhorn_iters=2,
            swiglu_limit=0.2,
            max_position_embeddings=32,
            layer_types=["linear_attention"] * 45,
            indexer_types=["full"] * 45,
        )
    )


@pytest.mark.parametrize(
    "build_model",
    [_axk2_model, _glm_moe_dsa_model, _hy_v3_model, _glm5_next_text_model],
    ids=["axk2", "glm_moe_dsa", "hy_v3", "glm5_next"],
)
def test_fp32_policy_targets_router_not_mlp_gates(build_model):
    import torch

    from gptqmodel.utils.hf import _compile_keep_in_fp32_matcher

    with torch.device("meta"):
        model = build_model()
    matcher = _compile_keep_in_fp32_matcher(model)
    router_weights = [name for name, _ in model.named_parameters() if name.endswith(".mlp.router.weight")]
    mlp_gates = [
        name
        for name, _ in model.named_parameters()
        if name.endswith(".gate.weight") and ".mlp." in name
    ]

    assert router_weights
    assert mlp_gates
    assert matcher is not None
    assert all(matcher(name) for name in router_weights)
    assert not any(matcher(name) for name in mlp_gates)


@pytest.mark.parametrize(
    "build_model",
    [_axk2_model, _glm_moe_dsa_model, _hy_v3_model],
    ids=["axk2", "glm_moe_dsa", "hy_v3"],
)
def test_half_precision_load_keeps_router_fp32_and_narrows_mlp_gates(tmp_path, build_model):
    import torch

    from gptqmodel import BACKEND, GPTQModel
    from tests.test_llama_local_port import save_tokenizer

    source = tmp_path / "source"
    build_model().save_pretrained(source)
    save_tokenizer(source)

    wrapper = GPTQModel.load(str(source), backend=BACKEND.TORCH, device="cpu", dtype=torch.float16)
    parameters = dict(wrapper.model.named_parameters())
    router_weights = [name for name in parameters if name.endswith(".mlp.router.weight")]
    mlp_gates = [
        name
        for name in parameters
        if name.endswith(".gate.weight") and ".mlp." in name
    ]

    assert router_weights
    assert mlp_gates
    assert all(parameters[name].dtype == torch.float32 for name in router_weights)
    assert all(parameters[name].dtype == torch.float16 for name in mlp_gates)
