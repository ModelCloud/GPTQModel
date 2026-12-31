# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class KimiK25QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE})
    SUPPORTS = caps.SDPA

    awq_groups_from_tree_order = True

    multimodal_core_required = ("language_model",)

    # Kimi-K2.5 wraps a DeepSeek-V3 text backbone with a vision tower and
    # projector. Quantize the language model and keep the vision path in base.
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.kimi_k25.native.Kimi_K25Config",
        model_class="gptqmodel.models.ports.kimi_k25.native.Kimi_K25ForConditionalGeneration",
        processor_class="gptqmodel.models.ports.kimi_k25.native.Kimi_K25Processor",
        tokenizer_class="gptqmodel.models.ports.kimi_k25.tokenization_kimi.TikTokenTokenizer",
    )

    require_trust_remote_code = False

    require_load_processor = True

    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"

    dynamic_expert_index = "n_routed_experts"

    layer_modules_strict = False

    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q_a_layernorm:!", "kv_a_layernorm:!",
                "q:0:q", "q_a_proj:0:q:in=h", "kv_a_proj_with_mqa:0:k:v:in=h",
                "q_b_proj:1:q:in=q_a", "kv_b_proj:1:k:v:in=kv_a", "out:2:o",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "": ("gate:0:in=x", "up:0:in=x", "down:1"),
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0:in=x", "up:0:in=x", "down:1"),
                },
                "shared_experts": ("gate:0:in=x", "up:0:in=x", "down:1"),
            },
        },
    ]

__all__ = ["KimiK25QModel"]
