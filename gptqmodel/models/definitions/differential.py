# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader


class DiffLlamaQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.differential.DiffLlamaConfig",
        model_class="gptqmodel.models.ports.differential.DiffLlamaForCausalLM",
    )
    pre_lm_head_norm_module = "model.norm"
    module_tree = ["model", "layers", "#", {
        "input_layernorm": ("input_layernorm:!",),
        "self_attn:!": ("q_proj:0", "k_proj:0", "v_proj:0", "o_proj:1"),
        "post_attention_layernorm": ("post_attention_layernorm:!",),
        "mlp": ("gate_proj:0", "up_proj:0", "down_proj:1"),
    }]

    def awq_fold_declarations(self, layer):
        # The differential and subnormalized attention layouts have no verified folds.
        return []


class BitNetQModel(DiffLlamaQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.differential.BitNetConfig",
        model_class="gptqmodel.models.ports.differential.BitNetForCausalLM",
    )
    module_tree = ["model", "layers", "#", {
        "input_layernorm": ("input_layernorm:!",),
        "self_attn": ("q_proj:0", "k_proj:0", "v_proj:0", "attn_sub_norm:!", "o_proj:1"),
        "post_attention_layernorm": ("post_attention_layernorm:!",),
        "mlp": ("gate_proj:0", "up_proj:0", "ffn_sub_norm:!", "down_proj:1"),
    }]
