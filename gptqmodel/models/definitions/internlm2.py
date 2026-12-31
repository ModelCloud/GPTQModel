# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class InternLM2QModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.internlm2.configuration_internlm2.InternLM2Config",
        model_class="gptqmodel.models.ports.internlm2.modeling_internlm2.InternLM2ForCausalLM",
        tokenizer_class="gptqmodel.models.ports.internlm2.tokenization_internlm2.InternLM2Tokenizer",
    )
    lm_head = "output"
    pre_lm_head_norm_module = "model.norm"

    @classmethod
    def checkpoint_key_for_save(cls, name: str) -> str:
        """Publish the released token-table and input norm names."""
        return name.replace(".token_embedding.", ".tok_embeddings.").replace(".input_layernorm.", ".attention_norm.")

    @classmethod
    def checkpoint_key_for_load(cls, name: str) -> str:
        return name.replace(".tok_embeddings.", ".token_embedding.").replace(".attention_norm.", ".input_layernorm.")

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("fused_qkv:0", "out:1"),
            "ffn_norm": ("ffn_norm:!",),
            "mlp": ("gate:0", "up:0", "down:1"),
        }
    ]
