# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader


class CTRLQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.ctrl.CTRLConfig",
        model_class="gptqmodel.models.ports.ctrl.CTRLLMHeadModel",
    )
    pre_lm_head_norm_module = "transformer.layernorm"
    module_tree = ["transformer", "h", "#", {
        "layernorm1": ("layernorm1:!:norm",),
        "multi_head_attention": ("Wq:0", "Wk:0", "Wv:0", "dense:1"),
        "layernorm2": ("layernorm2:!:norm",),
        "ffn": ("0:0", "2:1"),
    }]

    def awq_fold_declarations(self, layer):
        return []
