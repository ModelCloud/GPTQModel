# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..fusable import FusableConfig, LlamaFusableConfig
from ..ports.qwen3 import Qwen3Loader
from . import LlamaQModel


class Qwen3QModel(LlamaQModel):
    """
    Qwen3 inherits the Llama-style layout but inserts Q/K RMS norm layers
    ahead of the attention projections. We mark those helper modules as
    non-quantized so the layer walker captures the complete structure.
    """
    TRAITS = frozenset({caps.TRAIT.DENSE, caps.TRAIT.CAUSAL, caps.TRAIT.ROPE})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH


    fusable = FusableConfig("qwen3").merge(LlamaFusableConfig())

    loader = Qwen3Loader()

    shared_input_verified_model_types = frozenset({"qwen3"})

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!:norm",),
            "self_attn": (
                "q_norm:!:norm",
                "k_norm:!:norm",
                "q:0:in=x",
                "k:0:in=x",
                "v:0:in=x",
                "out:1",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!:norm",),
            "mlp": ("gate:0:in=x", "up:0:in=x", "down:1"),
        },
    ]
