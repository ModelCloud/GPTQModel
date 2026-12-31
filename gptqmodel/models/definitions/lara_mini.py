# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class LaraMiniQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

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
            "self_attn": ("q_norm:!", "k_norm:!", "q:0:in=x", "k:0:in=x", "v:0:in=x", "out:1"),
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
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "router": ("router:!",),
                "experts": {"#": ("gate:0:in=x", "up:0:in=x", "down:1")},
                "shared_expert": ("gate:0:in=x", "up:0:in=x", "down:1"),
            },
        },
    ]

    def awq_fold_declarations(self, layer):
        # Plain AWQ preserves the GDN projections, recurrent state and router
        # input without folding channels across nonlinear boundaries.
        return []
