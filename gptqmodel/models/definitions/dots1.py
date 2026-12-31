# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps
from gptqmodel.models.moe_lifecycle import GateUpDownMoELifecycleHooks

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


class Dots1QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    # allow missing expert modules on dense layers and support MoE expansion via config
    fusable = FusableConfig("dots1").merge(LlamaFusableConfig(), profiles=("qkv",))

    layer_modules_strict = False

    dynamic_expert_index = "n_routed_experts"

    pre_lm_head_norm_module = "model.norm"

    # awq scaling optimizations requires some modules within same subset to strictly match the shape of previous module
    # the out must match v or else scaling optimizations are skipped (GQA vs MHA)
    awq_scale_optimize_shape_dependent_modules = ["self_attn.out"]

    # MoE lifecycle hooks for gate/up/down pattern
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q_norm:!", "k_norm:!", "q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "": ("gate:0", "up:0", "down:1"),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
                "shared_experts": ("gate:0", "up:0", "down:1"),
            },
        }
    ]
