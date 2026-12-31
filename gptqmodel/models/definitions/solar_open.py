# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class SolarOpenQModel(BaseQModel):
    """GPTQ definition for Solar Open's GQA MoE decoder."""
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    fusable = FusableConfig("solar_open").merge(LlamaFusableConfig(), profiles=("qkv",))


    dynamic_expert_index = "n_routed_experts"

    pre_lm_head_norm_module = "model.norm"
    rotary_embedding = "model.rotary_emb"

    # Solar Open uses GQA, so out does not match v's shape.
    awq_scale_optimize_shape_dependent_modules = ["self_attn.out"]

    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                # Router weights and the score-correction bias remain dense.
                "router": ("router:!",),
                # Match SolarOpenMoE.forward(): routed experts execute before
                # the shared expert contribution is added.
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
                "shared_experts:0": ("gate:0", "up:0", "down:1"),
            },
        },
    ]


__all__ = ["SolarOpenQModel"]
