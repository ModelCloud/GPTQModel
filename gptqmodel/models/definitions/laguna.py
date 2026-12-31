# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class LagunaQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    # Laguna has a dense first MLP layer and sparse MoE layers after that.
    fusable = FusableConfig("laguna").merge(LlamaFusableConfig(), profiles=("qkv",))

    layer_modules_strict = False
    dynamic_expert_index = "num_experts"

    pre_lm_head_norm_module = "model.norm"

    # Defused Laguna experts follow the standard gate/up/down projection layout.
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
                "g_proj:!",
                "out:1",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                # Native Transformers uses the plural name, while Laguna S 2.1's
                # custom model code keeps the checkpoint's singular name.
                "shared_experts": ("gate:0", "up:0", "down:1"),
                "shared_expert": ("gate:0", "up:0", "down:1"),
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
                # Dense fallback used by Laguna's first decoder block.
                "": ("gate:0", "up:0", "down:1"),
            },
        },
    ]


__all__ = ["LagunaQModel"]
