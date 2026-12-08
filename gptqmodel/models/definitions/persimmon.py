# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader


class PersimmonQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.persimmon.PersimmonConfig",
        model_class="gptqmodel.models.ports.persimmon.PersimmonForCausalLM",
    )
    pre_lm_head_norm_module = "model.final_layernorm"
    module_tree = ["model", "layers", "#", {
        "input_layernorm": ("input_layernorm:!:norm",),
        "self_attn": ("query_key_value:0", "q_layernorm:!", "k_layernorm:!", "dense:1"),
        "post_attention_layernorm": ("post_attention_layernorm:!:norm",),
        "mlp": ("dense_h_to_4h:0", "dense_4h_to_h:1"),
    }]

    def awq_fold_declarations(self, layer):
        # Squared ReLU has degree two, so linear scale transfer is invalid.
        return []
