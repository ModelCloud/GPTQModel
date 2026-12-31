# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""OLMo Hybrid decoder layout.

OLMo Hybrid alternates three gated-DeltaNet ``linear_attn`` layers with one
full ``self_attn`` layer. Both block shapes carry checkpoint-owned,
non-quantized norms and the linear branch also owns a depthwise ``conv1d`` and
a gated output norm, so the generic Llama tree cannot resolve them through
``ModulePlan.find()``.
"""

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..fusable import FusableConfig, LlamaFusableConfig
from ..local import LocalModelLoader


class OlmoHybridQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    awq_groups_from_tree_order = True

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    fusable = FusableConfig("olmo_hybrid").merge(LlamaFusableConfig())

    pre_lm_head_norm_module = "model.norm"

    # Hybrid layers do not share a single block shape: the linear-attention
    # layers omit ``post_feedforward_layernorm`` and the full-attention layers
    # omit ``input_layernorm``. Missing declared subpaths are skipped per layer.
    layer_modules_strict = False

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": (
                "q:0:q",
                "q_norm:0:!",
                "k:0:k",
                "k_norm:0:!",
                "v:0:v",
                "out:1:o",
            ),
            # ``A_log`` and ``dt_bias`` are parameters of the DeltaNet module
            # itself, so the container must be an explicit dense owner too.
            "linear_attn:!": (
                "q:0:q",
                "k:0:k",
                "v:0:v",
                "a_proj:0:!",
                "b_proj:0:!",
                "g_proj:0",
                "out:1:o",
                "conv1d:0:!",
                "o_norm:0:!",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0:gate", "up:0:up", "down:1:down"),
            "post_feedforward_layernorm": ("post_feedforward_layernorm:!",),
        },
    ]

    def awq_post_norm_modules(self, layer):
        """Only the full-attention layer's `post_attn_layernorm` is a post-norm.

        ``OlmoHybridAttnDecoderLayer`` post-norms the attention output and
        adds it to the residual, so folding a consumer's input scale into that
        norm changes the layer output (measured 3.6e-1 on a tiny model).
        ``OlmoHybridLinearAttnDecoderLayer`` feeds the same-named norm
        straight into the MLP, where the fold is exact.
        """

        modules = super().awq_post_norm_modules(layer)
        if getattr(layer, "self_attn", None) is not None:
            modules.add("post_attn_layernorm")
        return modules


__all__ = ["OlmoHybridQModel"]
