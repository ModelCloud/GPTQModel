# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader


class XGLMQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.xglm.XGLMConfig",
        model_class="gptqmodel.models.ports.xglm.XGLMForCausalLM",
    )
    pre_lm_head_norm_module = "model.layer_norm"
    module_tree = ["model", "layers", "#", {
        "self_attn_layer_norm:!": (), "self_attn": ("q_proj:0", "k_proj:0", "v_proj:0", "out_proj:1"),
        "encoder_attn_layer_norm:?": (), "encoder_attn:?": (),
        "final_layer_norm:!": (), "fc1": ("fc1",), "fc2": ("fc2",),
    }]

    def awq_fold_declarations(self, layer):
        # Plain weight quantization preserves optional encoder context and residual paths.
        return []
