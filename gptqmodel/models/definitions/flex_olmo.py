# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..local import LocalModelLoader
from .olmoe import OlmoeQModel


class FlexOlmoQModel(OlmoeQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.flex_olmo.FlexOlmoConfig",
        model_class="gptqmodel.models.ports.flex_olmo.FlexOlmoForCausalLM",
    )
    fusable = None
    # Both norms operate on branch outputs; neither can be folded into a later projection.
    module_tree = [
        "model", "layers", "#", {
            "self_attn": ("q_proj:0", "k_proj:0", "v_proj:0", "q_norm:!", "k_norm:!", "o_proj:1"),
            "post_attention_layernorm": ("post_attention_layernorm:!:postnorm",),
            "mlp:moe": {
                "gate": ("gate:!",),
                "experts": {"#": ("gate_proj:0", "up_proj:0", "down_proj:1")},
            },
            "post_feedforward_layernorm": ("post_feedforward_layernorm:!:postnorm",),
        },
    ]
