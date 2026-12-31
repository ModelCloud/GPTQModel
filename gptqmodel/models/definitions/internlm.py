# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from . import LlamaQModel


class InternLMQModel(LlamaQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    fusable = None  # No qualified executor for this definition.

    loader = LocalModelLoader(
        "gptqmodel.models.ports.internlm.configuration_internlm.InternLMConfig",
        "gptqmodel.models.ports.internlm.modeling_internlm.InternLMForCausalLM",
        tokenizer_class="gptqmodel.models.ports.internlm.tokenization_internlm.InternLMTokenizer",
    )

    # Original InternLM checkpoints serialize per-layer rotary inv_freq. It is
    # a checkpoint-owned non-quantized buffer, not an undeclared runtime cache.
    module_tree = [
        "model", "layers", "#",
        {
            "input_layernorm": ("input_layernorm:!:norm",),
            "self_attn": ("rotary_emb:!", "q:0:q:in=x", "k:0:k:in=x",
                          "v:0:v:in=x", "out:1:o"),
            "post_attn_layernorm": ("post_attn_layernorm:!:norm",),
            "mlp": ("gate:0:gate:in=x", "up:0:up:in=x", "down:1:down"),
        },
    ]
