# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from ..base import AWQFoldDeclaration, BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


class GptNeoQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    fusable = FusableConfig("gpt_neo").merge(LlamaFusableConfig(), profiles=("qkv",))

    pre_lm_head_norm_module = "transformer.final_layernorm"
    lm_head = "lm_head"

    module_tree = [
        "transformer",
        "h",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": {
                "attention": ("q:0", "k:0", "v:0", "out:1")
            },
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            # GELU between the two projections is not positively homogeneous.
            "mlp": ("up:0:nosrc", "down:1"),
        }
    ]
    # `out_proj` carries no o role.
    awq_folds = (AWQFoldDeclaration("self_attn.attention.v", "self_attn.attention.out"),)
