# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
# Adapted from Defuser 0.0.35 for GPT-QModel.
from enum import Enum


class PATCH(str, Enum):
    REPLACE_MODULE = "replace_module"
    EXPERTS_DEFUSE = "experts_defuse"


_PACKAGE_NATIVE_PREFIX = "gptqmodel.models.ports.native."
_LEGACY_FRAMEWORK_PREFIX = "transformers.models."

# Legacy spellings whose package implementation lives under a different module
# or class name. Keys are normalized package-style paths.
_LEGACY_CLASS_ALIASES = {
    "gptqmodel.models.ports.native.diffusion_gemma.modeling_diffusion_gemma.DiffusionGemmaTextExperts":
        "gptqmodel.models.ports.native.gemma4.modeling_gemma4.Gemma4TextExperts",
    "gptqmodel.models.ports.native.inkling2_loop.modeling_inkling2_loop.Inkling2LoopExperts":
        "gptqmodel.models.ports.inkling2_loop.experts.Inkling2LoopExperts",
    "gptqmodel.models.ports.native.jetmoe.modeling_jetmoe.JetMoeParallelExperts":
        "gptqmodel.models.ports.jetmoe.JetMoeExpertLinear",
    "gptqmodel.models.ports.native.phi4_multimodal.modeling_phi4_multimodal.Phi4MultimodalAudioMLP":
        "gptqmodel.models.ports.native.phi4_multimodal.audio_encoder.Phi4MultimodalAudioMLP",
    "gptqmodel.models.ports.native.qwen3_omni_moe.modeling_qwen3_omni_moe.Qwen3OmniMoeThinkerTextSparseMoeBlock":
        "gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe.Qwen3MoeSparseMoeBlock",
    "gptqmodel.models.ports.native.qwen3_omni_moe.modeling_qwen3_omni_moe.Qwen3OmniMoeTalkerTextSparseMoeBlock":
        "gptqmodel.models.ports.native._qwen_hybrid.HybridMoE",
}


def normalize_module_class_path(class_path):
    """Return the package-owned class path for a runtime or legacy class path."""
    if not isinstance(class_path, str):
        return class_path
    if class_path.startswith(_LEGACY_FRAMEWORK_PREFIX):
        class_path = _PACKAGE_NATIVE_PREFIX + class_path[len(_LEGACY_FRAMEWORK_PREFIX):]
    return _LEGACY_CLASS_ALIASES.get(class_path, class_path)


MODEL_CONFIG = {
    "aria_text": {},
    "axk1": {},
    "beam": {},
    "mellum": {},
    "afmoe": {
        PATCH.EXPERTS_DEFUSE: [
            {
                "module_class": "gptqmodel.models.ports.native.afmoe.modeling_afmoe.AfmoeExperts",
                "forward_impl": "linear_loop",
            }
        ],
    },
    "axk2": {},
    "bailing_hybrid": {
        PATCH.EXPERTS_DEFUSE: [
            {
                "module_class": "gptqmodel.models.ports.native.bailing_hybrid.modeling_bailing_hybrid.BailingHybridExperts",
                "forward_impl": "linear_loop",
            }
        ],
    },
    "cohere2_moe": {},
    "dbrx": {},
    "deepseek_v2": {},
    "deepseek_ocr2": {},
    "inkling_mm_model": {},
    "inkling2_loop": {
        PATCH.EXPERTS_DEFUSE: [
            {
                # Inkling 2 Mini keeps routed experts as 3-D gate_up_proj /
                # down parameters. Expand them into per-expert Linear
                # modules so quantizers can discover and quantize each expert.
                "module_class": "gptqmodel.models.ports.inkling2_loop.experts.Inkling2LoopExperts",
                "forward_impl": "linear_loop",
            }
        ],
    },
    "deepseek_v3": {},
    "deepseek_v32": {},
    "deepseek_v4": {},
    "diffusion_gemma": {
        PATCH.EXPERTS_DEFUSE: [
            {
                # DiffusionGemma's fused experts need an instance-level
                # implementation after defusion so their per-expert Linear
                # leaves remain compatible with the upstream routing call.
                "module_class": (
                    "gptqmodel.models.ports.native.gemma4.modeling_gemma4."
                    "Gemma4TextExperts"
                ),
                "forward_impl": "linear_loop",
            }
        ],
    },
    "dots1": {},
    "ernie4_5_moe": {},
    "ernie4_5_vl_moe": {},
    "exaone_moe": {},
    "flex_olmo": {},
    "flint": {
        PATCH.EXPERTS_DEFUSE: [
            {
                # Flint keeps gate/up and down projections as 3-D expert
                # parameters. Expand them into per-expert Linear modules so
                # GPTQModel can discover and quantize every routed expert.
                "module_class": "gptqmodel.models.ports.native.flint.modeling_flint.FlintExperts",
                "forward_impl": "linear_loop",
            }
        ],
    },
    "glm": {},
    "glm4": {},
    "mixtral": {
        PATCH.REPLACE_MODULE: [
            (
                "gptqmodel.models.ports.native.mixtral.modeling_mixtral.MixtralSparseMoeBlock",
                "gptqmodel_torch.defusing.modeling.unfused_moe.mixtral.LinearMixtralSparseMoeBlock",
            )
        ],
    },
    "qwen2_moe": {
        PATCH.REPLACE_MODULE: [
            (
                "gptqmodel.models.ports.native.qwen2_moe.modeling_qwen2_moe.Qwen2MoeSparseMoeBlock",
                "gptqmodel_torch.defusing.modeling.unfused_moe.qwen2_moe.LinearQwen2MoeSparseMoeBlock",
            )
        ],
    },
    "qwen3_moe": {
        # structure path only replaces modeling structure
        PATCH.REPLACE_MODULE: [
            (
                "gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe.Qwen3MoeSparseMoeBlock",
                "gptqmodel_torch.defusing.modeling.unfused_moe.qwen3_moe.LinearQwen3MoeSparseMoeBlock",
            )
        ],
    },
    "qwen3_5_moe": {},
    "qwen3_5_moe_text": {},
    "iquest_q1": {
        PATCH.EXPERTS_DEFUSE: [
            {
                "module_class": "gptqmodel.models.ports.iquest_q1.modeling_iquest_q1.IQuestQ1Experts",
                "forward_impl": "linear_loop",
                "preserve_routing_weights_dtype": True,
            }
        ],
    },
    "step3p5": {
        PATCH.EXPERTS_DEFUSE: [
            {
                "module_class": "gptqmodel.models.ports.step3p5.modeling_step3p5.Step3p5Experts",
                "forward_impl": "linear_loop",
                "preserve_routing_weights_dtype": True,
            }
        ],
    },
    "step3p7": {
        PATCH.EXPERTS_DEFUSE: [
            {
                "module_class": "gptqmodel.models.ports.step3p7.modeling_step3p7.Step3p7Experts",
                "forward_impl": "linear_loop",
            }
        ],
    },
    "step5": {
        PATCH.EXPERTS_DEFUSE: [
            {
                "module_class": "gptqmodel.models.ports.step5.modeling_step5.Step5Experts",
                "forward_impl": "linear_loop",
                "preserve_routing_weights_dtype": True,
            }
        ],
    },
    "step5_vl": {
        PATCH.EXPERTS_DEFUSE: [
            {
                "module_class": "gptqmodel.models.ports.step5.modeling_step5.Step5Experts",
                "forward_impl": "linear_loop",
                "preserve_routing_weights_dtype": True,
            }
        ],
    },
    "qwen3_next": {
        PATCH.REPLACE_MODULE: [
            (
                "gptqmodel.models.ports.native.qwen3_next.modeling_qwen3_next.Qwen3NextSparseMoeBlock",
                "gptqmodel_torch.defusing.modeling.unfused_moe.qwen3_next.LinearQwen3NextSparseMoeBlock",
            )
        ],
    },
    "qwen3_omni_moe": {
        PATCH.REPLACE_MODULE: [
            (
                "gptqmodel.models.ports.native.qwen3_moe.modeling_qwen3_moe.Qwen3MoeSparseMoeBlock",
                "gptqmodel_torch.defusing.modeling.unfused_moe.qwen3_omni_moe.LinearQwen3OmniMoeThinkerTextSparseMoeBlock",
            ),
            (
                "gptqmodel.models.ports.native._qwen_hybrid.HybridMoE",
                "gptqmodel_torch.defusing.modeling.unfused_moe.qwen3_omni_moe.LinearQwen3OmniMoeTalkerTextSparseMoeBlock",
            ),
        ],
    },
    "qwen4_exp": {},
    "qwen4_exp_text": {},
    "glm4_moe": {
        PATCH.REPLACE_MODULE: [
            (
                "gptqmodel.models.ports.native.glm4_moe.modeling_glm4_moe.Glm4MoeMoE",
                "gptqmodel_torch.defusing.modeling.unfused_moe.glm4_moe.LinearGlm4MoeMoE",
            )
        ],
    },
    "glm4_moe_lite": {
        PATCH.REPLACE_MODULE: [
            (
                "gptqmodel.models.ports.native.glm4_moe_lite.modeling_glm4_moe_lite.Glm4MoeLiteMoE",
                "gptqmodel_torch.defusing.modeling.unfused_moe.glm4_moe_lite.LinearGlm4MoeLiteMoE",
            )
        ],
    },
    "glm4v": {
        PATCH.REPLACE_MODULE: [
            (
                "gptqmodel.models.ports.native.glm4v.modeling_glm4v.Glm4vTextMLP",
                "gptqmodel_torch.defusing.modeling.glm4v.LinearGlm4vTextMLP",
            )
        ],
    },
    "glm4v_moe": {},
    "glm4v_moe_text": {},
    "glm5_next": {
        PATCH.EXPERTS_DEFUSE: [
            {
                "module_class": "gptqmodel.models.ports.native.glm5_next.modeling_glm5_next.Glm5NextTextExperts",
                "forward_impl": "linear_loop",
            }
        ],
    },
    "glm_moe_dsa": {},
    "glm_ocr": {},
    "gpt_oss": {},
    "granitemoe": {},
    "granitemoehybrid": {},
    "granitemoe_swa": {},
    "granitemoeshared": {},
    "hunyuan_v1_moe": {},
    "hy_v3": {},
    "jamba": {},
    "jetmoe": {},
    # Native Transformers MoE backbones whose fused 3-D expert tensors the
    # generic experts pass already splits. Registering them lets
    # ``convert_model()`` report the conversion instead of returning False and
    # leaving routed experts fused.
    "kimi_k25": {},
    "kimi_linear": {},
    "laguna": {},
    "llama4": {
        PATCH.EXPERTS_DEFUSE: [
            {
                "module_class": "gptqmodel.models.ports.native.llama4.modeling_llama4.Llama4TextExperts",
                "forward_impl": "batched_input",
            }
        ],
    },
    "llama4_text": {
        PATCH.EXPERTS_DEFUSE: [
            {
                "module_class": "gptqmodel.models.ports.native.llama4.modeling_llama4.Llama4TextExperts",
                "forward_impl": "batched_input",
            }
        ],
    },
    "lfm2_moe": {},
    "longcat_flash": {},
    "mimo_v2_flash": {},
    "minimax": {},
    "minimax_m2": {},
    "minimax_m3_vl": {},
    "nemotron_h": {},
    "olmoe": {},
    "phi3": {},
    "phi3_v": {},
    "phi4_multimodal": {},
    "phimoe": {},
    "qwen3_vl_moe": {},
    "solar_open": {},
    "solar_open2": {},
    "unlimited_ocr": {},
    "hy_v4": {},
    "hy_v4_vl": {},
    "hy_v4_vl_text": {},
    "inkling2": {},
    "inkling2_text": {},
    "inkling2_loop_text": {},
    "minimax_m3_vl_text": {},
    "dots3_note": {},
    "dots3_note_text": {},
    "inkling_text": {},
    "zaya": {},
    "zamba2": {},
}


def get_checkpoint_conversion_mapping(model_type):
    """Return fresh checkpoint rules from the package-owned conversion table."""
    from gptqmodel_torch.runtime.checkpoint_engine import WeightConverter, WeightRenaming
    from gptqmodel_torch.runtime.conversion_mapping import (
        get_checkpoint_conversion_mapping as get_package_mapping,
    )

    if model_type not in {"mixtral", "glm4v"}:
        return get_package_mapping(model_type)

    from .checkpoint_ops import OwnedChunk, SplitFusedExpertDownProj, SplitFusedExpertGateUpProj

    if model_type == "mixtral":
        return [
            WeightRenaming(".block_sparse_moe.", ".mlp."),
            WeightRenaming(
                r".experts.(\d+).w1.weight", r".experts.\1.gate.weight"
            ),
            WeightRenaming(
                r".experts.(\d+).w2.weight", r".experts.\1.down.weight"
            ),
            WeightRenaming(r".experts.(\d+).w3.weight", r".experts.\1.up.weight"),
            WeightConverter(
                source_patterns=".experts.gate_up_proj",
                target_patterns=[
                    ".experts.0.gate.weight",
                    ".experts.0.up.weight",
                ],
                operations=[SplitFusedExpertGateUpProj()],
            ),
            WeightConverter(
                source_patterns=".experts.down",
                target_patterns=".experts.0.down.weight",
                operations=[SplitFusedExpertDownProj()],
            ),
        ]
    return [
        WeightConverter(
            source_patterns="mlp.gate_up_proj.weight",
            target_patterns=["mlp.gate.weight", "mlp.up.weight"],
            operations=[OwnedChunk(dim=0)],
        ),
    ]
