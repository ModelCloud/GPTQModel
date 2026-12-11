# SPDX-License-Identifier: Apache-2.0
from gptqmodel.models.base import BaseQModel
from gptqmodel.models.local import LocalModelLoader
from gptqmodel.models.moe_lifecycle import GateUpDownMoELifecycleHooks


class LLaDA2MoeQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.llada2.configuration_llada2_moe.LLaDA2MoeConfig",
        model_class="gptqmodel.models.ports.llada2.modeling_llada2_moe.LLaDA2MoeModelLM",
    )

    pre_lm_head_norm_module = "model.norm"

    dynamic_expert_index = "num_experts"

    layer_modules_strict = False

    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "attention": (
                "fused_qkv:0",
                "query_layernorm:!",
                "key_layernorm:!",
                "out:1",
            ),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp:moe:?": {
                "router": ("router:!", "expert_bias:!"),
                "": ("gate:0", "up:0", "down:1"),
                "shared_experts": ("gate:0", "up:0", "down:1"),
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
            },
        },
    ]
