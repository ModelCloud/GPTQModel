# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from .qwen3_moe import Qwen3MoeQModel


class AriaTextQModel(Qwen3MoeQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.aria_text.AriaTextConfig",
        model_class="gptqmodel.models.ports.aria_text.AriaTextForCausalLM",
    )
    fusable = None
    defuser_generic_experts = True
    dynamic_expert_index = "moe_num_experts"
    # Preserve the routing scores. Shared and selected expert inputs come from the same norm.
    module_tree = [
        "model", "layers", "#", {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0:in=x", "k:0:in=x", "v:0:in=x", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "router": ("router:!",),
                "experts": {"#": ("gate:0:in=x", "up:0:in=x", "down:1")},
                "shared_experts": ("gate:0:in=x", "up:0:in=x", "down:1"),
            },
        },
    ]
