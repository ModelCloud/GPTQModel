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
    pre_lm_head_norm_module = "gpt_neox_japanese.final_layernorm"
    module_tree = ["gpt_neox_japanese", "layers", "#", {
        "input_layernorm": ("input_layernorm:!:norm",),
        "self_attn": ("fused_qkv:0", "out_bias:!", "out:1"),
        "post_attention_layernorm": ("post_attention_layernorm:!:norm",),
        "mlp": ("up:0", "down:1"),
    }]

    def awq_fold_declarations(self, layer):
        # GELU prevents a linear fold through the feed-forward activation.
        return []
