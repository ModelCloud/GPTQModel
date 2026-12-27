# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from ..base import BaseQModel
from ..local import LocalModelLoader


class DbrxConvertedQModel(BaseQModel):
    awq_groups_from_tree_order = True

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.dbrx_converted.configuration_dbrx.DbrxConfig",
        model_class="gptqmodel.models.ports.dbrx_converted.modeling_dbrx.DbrxForCausalLM",
    )

    # DBRX stores its expert cardinality under the nested ``ffn_config``; the
    # base ``_expert_count_config`` resolver follows that nesting.
    dynamic_expert_index = "moe_num_experts"

    pre_lm_head_norm_module = "transformer.final_layernorm"

    module_tree= [
        "transformer",
        "blocks",
        "#",
        {
            "norm_attn_norm": {
                "norm_1": ("norm_1:!",),
                "self_attn": ("q:0", "k:0", "v:0", "out:1"),
                "norm_2": ("norm_2:!",),
            },
            "ffn:moe": {
                "router": {
                    "layer": ("layer:!",),
                },
                "experts": {
                    "mlp": {
                        # `w2(act(w1(x)) * v1(x))`: `v1` is the linear (up)
                        # branch. Without the role, `w1` was inferred as the
                        # only gate/up member and folded across the activation.
                        "#": ("w1:0:gate", "v1:0:up", "w2:1:down"),
                    },
                },
            },
        }
    ]

    def awq_get_modules_for_scaling(self, module, input_feat, module_kwargs):
        nodes = super().awq_get_modules_for_scaling(module, input_feat, module_kwargs)
        attention = getattr(getattr(module, "norm_attn_norm", None), "self_attn", None)
        if getattr(attention, "clip_qkv", None) is None:
            return nodes
        # `clip_qkv` clamps the q/k/v outputs, so dividing `v`'s rows by a
        # scale is not undone by `out_proj`. The norm -> q/k/v fold keeps the
        # projection outputs, and therefore the clamp, exact.
        v = getattr(attention, "v", None)
        return [node for node in nodes if node.get("prev_op") is not v]
