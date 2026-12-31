# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class CTRLQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.ctrl.CTRLConfig",
        model_class="gptqmodel.models.ports.ctrl.CTRLLMHeadModel",
    )
    pre_lm_head_norm_module = "transformer.layernorm"
    module_tree = ["transformer", "h", "#", {
        "layernorm1": ("layernorm1:!:norm",),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "layernorm2": ("layernorm2:!:norm",),
        "mlp": ("0:0", "2:1"),
    }]

    def awq_fold_declarations(self, layer):
        return []
