# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


# Both DeepSeek-v2 and DeepSeek-v2-lite are supported in this model def
class DeepSeekV2QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.MLA, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.deepseek_v2.configuration_deepseek_v2.DeepseekV2Config",
        model_class="gptqmodel.models.ports.deepseek_v2.modeling_deepseek_v2.DeepseekV2ForCausalLM",
    )

    # allow dynamic expert index for layer_modules so we don't need to write out 64 layers here
    # config.num_experts contains the actual expert count used for index
    dynamic_expert_index = "n_routed_experts"

    pre_lm_head_norm_module = "model.norm"

    # MoE lifecycle hooks for gate/up/down pattern
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    # DeepSeek V2-Lite uses dynamic modules based on lora(rank):
    # https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/blob/main/modeling_deepseek.py#L712
    layer_modules_strict = False

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            # Split the MLA projections the same way as DeepSeek-V3: q_a/kv_a
            # produce the low-rank states, q_b/kv_b consume them, and out
            # consumes the attention output built from kv_b. Neither kv
            # projection's output is out's input, so neither is an AWQ
            # source for it (`nosrc`), even when the widths coincide.
            "self_attn": (
                "q_a_proj:0:q", "q_a_layernorm:!", "q_b_proj:1:q:in=q_a", "q:0:q",
                "kv_a_proj_with_mqa:0:k:v:nosrc", "kv_a_layernorm:!", "kv_b_proj:1:k:v:in=kv_a:nosrc", "out:2:o",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "router": ("router:!",),
                "": ("gate:0:gate", "up:0:up", "down:1:down"),
                "experts": {
                    "#": ("gate:0:gate", "up:0:up", "down:1:down"),
                },
                "shared_experts": ("gate:0:gate", "up:0:up", "down:1:down"),
            },
        }
    ]
