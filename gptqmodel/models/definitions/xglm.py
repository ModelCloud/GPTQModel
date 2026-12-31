# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class XGLMQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    lazy_checkpoint_aliases = (
        (r"\.cross_attn\.", ".encoder_attn."),
        (r"\.cross_attn_layer_norm\.", ".encoder_attn_layer_norm."),
        (r"\.up\.", ".fc1."),
        (r"\.down\.", ".fc2."),
    )

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.xglm.XGLMConfig",
        model_class="gptqmodel.models.ports.xglm.XGLMForCausalLM",
    )
    pre_lm_head_norm_module = "model.layer_norm"
    module_tree = ["model", "layers", "#", {
        "self_attn_layer_norm:!": (), "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "cross_attn_layer_norm:?": (), "cross_attn:?": (),
        "final_layernorm:!": (), "up": ("up",), "down": ("down",),
    }]

    def awq_fold_declarations(self, layer):
        # Plain weight quantization preserves optional encoder context and residual paths.
        return []
