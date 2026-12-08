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

    pre_lm_head_norm_module = "transformer.ln_f"
    lm_head = "lm_head"

    module_tree = [
        "transformer",
        "h",
        "#",
        {
            "ln_1": ("ln_1:!",),
            "attn": {
                "attention": ("q_proj:0", "k_proj:0", "v_proj:0", "out_proj:1")
            },
            "ln_2": ("ln_2:!",),
            # GELU between the two projections is not positively homogeneous.
            "mlp": ("c_fc:0:nosrc", "c_proj:1"),
        }
    ]
    # `out_proj` carries no o role.
    awq_folds = (AWQFoldDeclaration("attn.attention.v_proj", "attn.attention.out_proj"),)
