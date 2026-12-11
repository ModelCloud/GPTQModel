# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from ..base import AWQFoldDeclaration, BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


class GptJQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    shared_input_verified_model_types = frozenset({"gptj"})

    fusable = FusableConfig("gptj").merge(LlamaFusableConfig(), profiles=("qkv",))

    pre_lm_head_norm_module = "transformer.final_layernorm"

    module_tree = [
        "transformer",
        "h",
        "#",
        {
            # GPT-J runs attention and the MLP in parallel from ``input_layernorm``; the
            # attention output projection is added to the residual, and the MLP
            # output projection follows the GELU.
            "input_layernorm": ("input_layernorm:!:nosrc",),
            "self_attn": ("q:0:in=x", "k:0:in=x", "v:0:in=x", "out:1:nosrc"),
            "mlp": ("fc_in:0:nosrc", "fc_out:1"),
        }
    ]
    # `out` carries no o role.
    awq_folds = (AWQFoldDeclaration("self_attn.v", "self_attn.out"),)
