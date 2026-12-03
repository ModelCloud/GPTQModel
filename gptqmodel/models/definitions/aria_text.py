# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..local import LocalModelLoader
from .qwen3_moe import Qwen3MoeQModel


class AriaTextQModel(Qwen3MoeQModel):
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
            "self_attn": ("q_proj:0:in=x", "k_proj:0:in=x", "v_proj:0:in=x", "o_proj:1"),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp:moe": {
                "router": ("router:!",),
                "experts": {"#": ("gate_proj:0:in=x", "up_proj:0:in=x", "down_proj:1")},
                "shared_experts": ("gate_proj:0:in=x", "up_proj:0:in=x", "down_proj:1"),
            },
        },
    ]
