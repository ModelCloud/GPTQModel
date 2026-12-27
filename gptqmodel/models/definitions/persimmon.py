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
        "self_attn": ("fused_qkv:0", "q_norm:!", "k_norm:!", "out:1"),
        "post_attention_layernorm": ("post_attention_layernorm:!:norm",),
        "mlp": ("up:0", "down:1"),
    }]

    def awq_fold_declarations(self, layer):
        # Squared ReLU has degree two, so linear scale transfer is invalid.
        return []
