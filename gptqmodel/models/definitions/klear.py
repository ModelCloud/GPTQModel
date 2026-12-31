# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class KlearQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    # Restrict opt-in to routed experts. The shared expert and dense MLP
    # paths have their own caller semantics.
    fusable = FusableConfig(("Klear", "klear")).with_routed_lora()
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.klear.configuration_klear.KlearConfig",
        model_class="gptqmodel.models.ports.klear.modeling_klear.KlearMoeForCausalLM",
    )
    layer_modules_strict = False
    dynamic_expert_index = "num_experts"

    pre_lm_head_norm_module = "model.norm"

    # MoE lifecycle hooks for gate/up/down pattern
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "q_norm:!", "k_norm:!", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe:?": {
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
                "coefficient": ("coefficient:!",),
                "shared_experts": ("gate:0", "up:0", "down:1"),
                "gate:0": ("gate:0",),
                "up:0": ("up:0",),
                "down:1": ("down:1",),
            }
        }
    ]

