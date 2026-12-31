# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class Glm4MoeLiteQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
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
            "self_attn": ("q:0", "q_a_proj:0", "kv_a_proj_with_mqa:0", "q_b_proj:1:in=q_a", "kv_b_proj:1:in=kv_a", "out:2"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe:?": {
                "router": ("router:!",),
                "experts:0": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
                "shared_experts:0": ("gate:0", "up:0", "down:1"),
                "": ("gate:0", "up:0", "down:1"),
            },
        }
    ]


__all__ = ["Glm4MoeLiteQModel"]
