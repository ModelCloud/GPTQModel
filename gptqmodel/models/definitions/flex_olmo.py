# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from .olmoe import OlmoeQModel


class FlexOlmoQModel(OlmoeQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.flex_olmo.FlexOlmoConfig",
        model_class="gptqmodel.models.ports.flex_olmo.FlexOlmoForCausalLM",
    )
    fusable = None
    # Both norms operate on branch outputs; neither can be folded into a later projection.
    module_tree = [
        "model", "layers", "#", {
            "self_attn": ("q:0", "k:0", "v:0", "q_norm:!", "k_norm:!", "out:1"),
            "post_attn_layernorm": ("post_attn_layernorm:!:postnorm",),
            "mlp:moe": {
                "router": ("router:!",),
                "experts": {"#": ("gate:0", "up:0", "down:1")},
            },
            "post_feedforward_layernorm": ("post_feedforward_layernorm:!:postnorm",),
        },
    ]
