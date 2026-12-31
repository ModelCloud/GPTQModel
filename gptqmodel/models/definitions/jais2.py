# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class Jais2QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.jais2.Jais2Config",
        model_class="gptqmodel.models.ports.jais2.Jais2ForCausalLM",
    )
    pre_lm_head_norm_module = "model.norm"
    module_tree = ["model", "layers", "#", {
        "input_layernorm": ("input_layernorm:!:norm",),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "post_attn_layernorm": ("post_attn_layernorm:!:norm",),
        "mlp": ("up:0", "down:1"),
    }]

    def awq_fold_declarations(self, layer):
        # Squared ReLU has degree two, so linear scale transfer is invalid.
        return []
