# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class LaraMiniQModel(BaseQModel):
    defuser_generic_experts = True
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.lara_mini.LaraMiniConfig",
        model_class="gptqmodel.models.ports.lara_mini.LaraMiniForCausalLM",
    )
    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"
    layer_modules_strict = False
    dynamic_expert_index = "num_experts"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()
    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q_norm:!", "k_norm:!", "q_proj:0:in=x", "k_proj:0:in=x", "v_proj:0:in=x", "o_proj:1"),
            "linear_attn": (
                "A_log:!",
                "dt_bias:!",
                "conv1d:!",
                "norm:!",
                "in_proj_qkv:0:in=x",
                "in_proj_z:0:in=x",
                "in_proj_a:!",
                "in_proj_b:!",
                "out_proj:1",
            ),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp:moe": {
                "gate": ("gate:!",),
                "experts": {"#": ("gate_proj:0:in=x", "up_proj:0:in=x", "down_proj:1")},
                "shared_expert": ("gate_proj:0:in=x", "up_proj:0:in=x", "down_proj:1"),
            },
        },
    ]

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        # Plain AWQ preserves the GDN projections, recurrent state and router
        # input without folding channels across nonlinear boundaries.
        return []
