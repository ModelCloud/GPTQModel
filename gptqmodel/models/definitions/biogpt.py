# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader


class BioGptQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.biogpt.BioGptConfig",
        model_class="gptqmodel.models.ports.biogpt.BioGptForCausalLM",
    )
    lm_head = "output_projection"
    pre_lm_head_norm_module = "biogpt.layer_norm"
    module_tree = ["biogpt", "layers", "#", {
        "self_attn_layer_norm": ("self_attn_layer_norm:!:norm",),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "final_layernorm": ("final_layernorm:!:norm",),
        "fc1": ("fc1",),
        "fc2": ("fc2",),
    }]

    def awq_fold_declarations(self, layer):
        # GELU is not positively homogeneous.
        return []
