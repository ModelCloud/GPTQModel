# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks
from .glm4v import Glm4vGPTQ


class Glm4vMoeQModel(Glm4vGPTQ):
    TRAITS = frozenset({caps.TRAIT.MOE})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForImageTextToText",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
    )

    require_load_processor = True

    fusable = FusableConfig("glm4v_moe").merge(LlamaFusableConfig(), profiles=("qkv",))

    dynamic_expert_index = "n_routed_experts"

    layer_modules_strict = False

    pre_lm_head_norm_module = "model.language_model.norm"
    rotary_embedding = "model.language_model.rotary_emb"

    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "language_model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
                "shared_experts": {
                    "gate": ("gate:0",),
                    "up": ("up:0",),
                    "down": ("down:1",),
                },
                "": ("gate:0", "up:0", "down:1"),
            },
        },
    ]


class Glm4vMoeTextQModel(Glm4vMoeQModel):
    TRAITS = frozenset({caps.TRAIT.MOE})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    fusable = FusableConfig("glm4v_moe_text").merge(Glm4vMoeQModel.fusable)

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeModel",
    )

    require_load_processor = False

    pre_lm_head_norm_module = "norm"
    rotary_embedding = "rotary_emb"

    module_tree = [
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "router": ("router:!",),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
                "shared_experts": {
                    "gate": ("gate:0",),
                    "up": ("up:0",),
                    "down": ("down:1",),
                },
                "": ("gate:0", "up:0", "down:1"),
            },
        },
    ]

    @classmethod
    def get_base_modules(cls, model):
        return [
            name
            for name, _ in model.named_children()
            if name != "layers"
        ]


__all__ = ["Glm4vMoeQModel", "Glm4vMoeTextQModel"]
