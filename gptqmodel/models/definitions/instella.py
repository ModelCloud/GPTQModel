# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from . import LlamaQModel


class InstellaQModel(LlamaQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    fusable = None  # No qualified executor for this definition.

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.instella.InstellaConfig",
        model_class="gptqmodel.models.ports.instella.InstellaForCausalLM",
    )

    # Instella names its decoder norms `pre_attn_layernorm` and
    # `pre_feedforward_layernorm` (modeling_instella.py:663-664), not the Llama
    # `input_layernorm` / `post_attn_layernorm`. Inheriting the Llama tree
    # left q/k/v without a scaling source and let AWQ fold `mlp.gate/up` into
    # `self_attn.out`, across the residual add (PPL 14616 vs RTN 27.71).
    module_tree = [
        "model",
        "layers",
        "#",
        {
            "pre_attn_layernorm": ("pre_attn_layernorm:!:norm",),
            "self_attn": (
                "q_norm:!:norm", "k_norm:!:norm",
                "q:0:q", "k:0:k", "v:0:v", "out:1:o",
            ),
            "pre_feedforward_layernorm": ("pre_feedforward_layernorm:!:norm",),
            "mlp": ("gate:0:gate", "up:0:up", "down:1:down"),
        },
    ]
