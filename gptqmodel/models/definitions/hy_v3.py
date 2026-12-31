# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class HYV3QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    # HYV3 uses a dense first MLP layer and sparse MoE layers after it.
    fusable = FusableConfig("hy_v3").merge(LlamaFusableConfig(), profiles=("qkv",))

    layer_modules_strict = False
    dynamic_expert_index = "num_experts"

    pre_lm_head_norm_module = "model.norm"

    awq_scale_optimize_shape_dependent_modules = ["self_attn.out"]

    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q_norm:!",
                "k_norm:!",
                "q:0",
                "k:0",
                "v:0",
                "out:1",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
                "shared_experts": ("gate:0", "up:0", "down:1"),
                "": ("gate:0", "up:0", "down:1"),
            },
        },
    ]


__all__ = ["HYV3QModel"]
