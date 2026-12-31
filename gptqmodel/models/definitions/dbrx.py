# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class DbrxQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    awq_groups_from_tree_order = True
    dynamic_expert_index = "moe_num_experts"
    pre_lm_head_norm_module = "transformer.final_layernorm"

    module_tree = [
        "transformer", "blocks", "#",
        {
            "norm_attn_norm": {
                "norm_1": ("norm_1:!",),
                "self_attn": ("fused_qkv:0", "out:1"),
                "norm_2": ("norm_2:!",),
            },
            "mlp:moe": {
                "router": {"layer": ("layer:!",)},
                "experts": {"#": ("gate:0", "up:0", "down:1")},
            },
        },
    ]
