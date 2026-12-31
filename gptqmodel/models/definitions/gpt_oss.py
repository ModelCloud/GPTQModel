# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


class GPTOSSGPTQ(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    fusable = FusableConfig("gpt_oss").merge(LlamaFusableConfig(), profiles=("qkv",))

    shared_input_verified_model_types = frozenset({"gpt_oss"})

    dynamic_expert_index = "num_local_experts"
    published_moe_router_name = "router"

    pre_lm_head_norm_module = "model.norm"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0:in=x", "k:0:in=x", "v:0:in=x", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp:moe": {
                "experts": {
                    # `(clamp(up) + 1) * glu` is not homogeneous in up, so
                    # a scale folded into up does not reach down.
                    "#": ("gate:0:in=x", "up:0:in=x:nosrc", "down:1"),
                },
            }
        }
    ]
