# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader


class GPTNeoXJapaneseQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.gpt_neox_japanese.GPTNeoXJapaneseConfig",
        model_class="gptqmodel.models.ports.gpt_neox_japanese.GPTNeoXJapaneseForCausalLM",
    )
    lm_head = "embed_out"
    pre_lm_head_norm_module = "gpt_neox_japanese.final_layer_norm"
    module_tree = ["gpt_neox_japanese", "layers", "#", {
        "input_layernorm": ("input_layernorm:!:norm",),
        "attention": ("query_key_value:0", "dense_bias:!", "dense:1"),
        "post_attention_layernorm": ("post_attention_layernorm:!:norm",),
        "mlp": ("dense_h_to_4h:0", "dense_4h_to_h:1"),
    }]

    def awq_fold_declarations(self, layer):
        # GELU prevents a linear fold through the feed-forward activation.
        return []
