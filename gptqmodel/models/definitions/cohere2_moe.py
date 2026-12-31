# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class Cohere2MoeQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )
    # Cohere2-MoE uses dense prefix layers followed by routed MoE layers, both
    # under the same `mlp` attribute.
    fusable = FusableConfig("cohere2_moe").merge(LlamaFusableConfig(), profiles=("qkv",))

    layer_modules_strict = False
    dynamic_expert_index = "num_experts"

    pre_lm_head_norm_module = "model.norm"

    # Cohere2-MoE uses a parallel residual block:
    #   norm -> attention
    #        -> dense MLP or routed MoE
    #   residual + attention + mlp
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "mlp:moe": {
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
                # Shared experts read the same parallel-block norm as the routed
                # experts, so they must be folded into the same scaling group.
                "shared_experts": ("gate:0", "up:0", "down:1"),
                # Dense fallback used by Cohere2-MoE prefix decoder blocks.
                "": ("gate:0", "up:0", "down:1"),
            },
        },
    ]


__all__ = ["Cohere2MoeQModel"]
