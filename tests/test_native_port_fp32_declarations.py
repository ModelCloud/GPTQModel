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
        ["e_score_correction_bias", "gate.weight"], ["indexer.weights_proj"],
    ),
    (
        "bailing_hybrid", "modeling_bailing_hybrid", "BailingHybridPreTrainedModel",
        ["e_score_correction_bias", "gate.weight", "conv1d", "dt_bias", "A_log"], [],
    ),
    ("deepseek_ocr2", "modeling_deepseek_ocr2", "DeepseekOcr2TextPreTrainedModel", ["gate.weight"], []),
    ("deepseek_v2", "modeling_deepseek_v2", "DeepseekV2PreTrainedModel", ["gate.weight"], []),
    (
        "deepseek_v3", "modeling_deepseek_v3", "DeepseekV3PreTrainedModel",
        ["e_score_correction_bias", "gate.weight"], [],
    ),
    (
        "deepseek_v32", "modeling_deepseek_v32", "DeepseekV32PreTrainedModel",
        ["e_score_correction_bias", "gate.weight"], [],
    ),
    (
        "dots1", "modeling_dots1", "Dots1PreTrainedModel",
        ["e_score_correction_bias", "gate.weight"], [],
    ),
    (
        "dots3_note", "modeling_dots3_note", "Dots3NotePreTrainedModel",
        ["e_score_correction_bias", "gate.weight"], [],
    ),
    (
        "ernie4_5_vl_moe", "modeling_ernie4_5_vl_moe", "Ernie4_5_VLMoeForConditionalGeneration",
        ["gate.weight", "e_score_correction_bias"], [],
    ),
    ("flint", "modeling_flint", "FlintPreTrainedModel", ["gate.weight", "sinks"], []),
    (
        "glm4v_moe", "modeling_glm4v_moe", "Glm4vMoeForConditionalGeneration",
        ["e_score_correction_bias", "gate.weight"], [],
    ),
    (
        "hy_v3", "modeling_hy_v3", "HYV3PreTrainedModel",
        ["e_score_correction_bias", "gate.weight"], [],
    ),
    (
        "inkling", "modeling_inkling", "InklingPreTrainedModel",
        ["attn_sconv", "mlp_sconv", "k_sconv", "v_sconv", "e_score_correction_bias", "gate.global_scale"], [],
    ),
    (
        "mimo_v2_flash", "modeling_mimo_v2_flash", "MiMoV2FlashPreTrainedModel",
        ["e_score_correction_bias", "mlp.gate.weight"], [],
    ),
    (
        "nemotron_h", "modeling_nemotron_h", "NemotronHForCausalLM",
        ["e_score_correction_bias", "gate.weight"], [],
    ),
    (
        "qwen2_5_omni", "modeling_qwen2_5_omni", "Qwen2_5OmniForConditionalGeneration",
        ["token2wav"], [],
    ),
    (
        "solar_open", "modeling_solar_open", "SolarOpenPreTrainedModel",
        ["e_score_correction_bias", "gate.weight"], [],
    ),
    (
        "unlimited_ocr", "modeling_unlimited_ocr", "UnlimitedOcrTextPreTrainedModel",
        ["gate.weight"], [],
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
