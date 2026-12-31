# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


class Ernie4_5_MoeQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )
    fusable = FusableConfig("ernie4_5_moe").merge(LlamaFusableConfig(), profiles=("qkv",))

    support_batch_quantize = False
    layer_modules_strict = False

    dynamic_expert_index = "moe_num_experts"

    pre_lm_head_norm_module = "model.norm"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "gate": ("gate",),
                "up": ("up",),
                "down": ("down",),
                "router": ("router:!", "moe_statics:!"),
                "shared_experts": {
                    "gate": ("gate:0",),
                    "up": ("up:0",),
                    "down": ("down:1",),
                },
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
            },
        }
    ]

