# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


class GraniteMoeQModel(BaseQModel):
    """Quantization definition for the Transformers Granite MoE decoder.

    Defuser expands Granite's packed expert projections into numbered expert
    containers exposing ``gate``/``up``/``down`` leaves.
    """
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )
    fusable = FusableConfig("granitemoe").merge(LlamaFusableConfig(), profiles=("qkv",))


    layer_modules_strict = False
    dynamic_expert_index = "num_local_experts"
    published_moe_router_name = "router"

    pre_lm_head_norm_module = "model.norm"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("q:0", "k:0", "v:0", "out:1"),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "block_sparse_moe:moe:?": {
                "experts": {
                    "#": ("gate:0", "up:0", "down:1"),
                },
            },
        },
    ]


__all__ = ["GraniteMoeQModel"]
