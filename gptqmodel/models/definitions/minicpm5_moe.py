# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class MiniCPM5MoeQModel(BaseQModel):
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
            "self_attn": ("q_gate_proj:0:in=x", "k_proj:0:in=x", "v_proj:0:in=x", "o_proj:1"),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp:moe": {
                "gate": ("gate:!", "e_score_correction_bias:!"),
                "shared_experts": ("gate_proj:0:in=x", "up_proj:0:in=x", "down_proj:1"),
                "experts": {"#": ("gate_proj:0:in=x", "up_proj:0:in=x", "down_proj:1")},
                "": ("gate_proj:0:in=x", "up_proj:0:in=x", "down_proj:1"),
            },
        },
    ]

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        # Plain AWQ. The mixed query/gate projection and shared router input
        # require dedicated neutral-fold qualification before enabling scaling.
        return []
