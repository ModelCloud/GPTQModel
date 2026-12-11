# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader


class OpenAIGPTQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.openai_gpt.OpenAIGPTConfig",
        model_class="gptqmodel.models.ports.openai_gpt.OpenAIGPTLMHeadModel",
    )
    module_tree = ["transformer", "h", "#", {
        "self_attn": ("fused_qkv:0", "out:1"),
        "input_layernorm": ("input_layernorm:!:norm",),
        "mlp": ("up:0", "down:1"),
        "post_attention_layernorm": ("post_attention_layernorm:!:nosrc",),
    }]

    def awq_fold_declarations(self, layer):
        # This post-norm layout has no fold through the GELU activation.
        return []
