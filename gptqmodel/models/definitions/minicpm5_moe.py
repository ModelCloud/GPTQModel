# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class MiniCPM5MoeQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    defuser_generic_experts = True
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.minicpm5_moe.MiniCPM5MoeConfig",
        model_class="gptqmodel.models.ports.minicpm5_moe.MiniCPM5MoeForCausalLM",
    )
    dynamic_expert_index = "n_routed_experts"
    pre_lm_head_norm_module = "model.norm"
    layer_modules_strict = False
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()
    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q_gate_proj:0:in=x", "k:0:in=x", "v:0:in=x", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "router": ("router:!", "e_score_correction_bias:!"),
                "shared_experts": ("gate:0:in=x", "up:0:in=x", "down:1"),
                "experts": {"#": ("gate:0:in=x", "up:0:in=x", "down:1")},
                "": ("gate:0:in=x", "up:0:in=x", "down:1"),
            },
        },
    ]

    def awq_fold_declarations(self, layer):
        # Plain AWQ. The mixed query/gate projection and shared router input
        # require dedicated neutral-fold qualification before enabling scaling.
        return []
