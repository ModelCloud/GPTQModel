# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""OLMo 2 decoder layout.

OLMo 2 inherits the Llama block layout but adds per-head Q/K RMSNorm inside
attention and a second RMSNorm after the MLP. Both are checkpoint-owned and
non-quantized, so they must appear as excluded leaves in the module tree; the
generic Llama tree cannot resolve them through ``ModulePlan.find()``.
"""

from gptqmodel import capabilities as caps

from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader
from . import LlamaQModel


class Olmo2QModel(LlamaQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )
    fusable = FusableConfig("olmo2").merge(LlamaFusableConfig())

    shared_input_verified_model_types = frozenset({"olmo2"})

    pre_lm_head_norm_module = "model.norm"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            # OLMo 2 normalizes only after attention and after the MLP; there is
            # no pre-attention `input_layernorm` on the decoder layer.
            "self_attn": (
                "q:0:q:in=x",
                "q_norm:0:!",
                "k:0:k:in=x",
                "k_norm:0:!",
                "v:0:v:in=x",
                "out:1:o",
            ),
            # OLMo 2 normalizes the attention output and then *adds* it to the
            # residual, so this norm's output is not the MLP input.
            "post_attn_layernorm": ("post_attn_layernorm:!:norm:postnorm",),
            "mlp": ("gate:0:gate:in=x", "up:0:up:in=x", "down:1:down"),
            "post_feedforward_layernorm": ("post_feedforward_layernorm:!",),
        },
    ]


__all__ = ["Olmo2QModel"]
