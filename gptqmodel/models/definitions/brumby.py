# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class BrumbyQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.brumby.configuration_brumby.BrumbyConfig",
        model_class="gptqmodel.models.ports.brumby.modeling_brumby.BrumbyForCausalLM",
    )

    pre_lm_head_norm_module = "model.norm"

    module_tree = [
        "model",
        "layers",
        "#",
        {
            "input_layernorm": ("input_layernorm:0:!",),
            "self_attn": (
                "q:0",
                "k:0",
                "v:0",
                "g_proj:0:!",
                "out:1",
                "q_norm:0:!",
                "k_norm:0:!",
            ),
            "post_attn_layernorm": ("post_attn_layernorm:1:!",),
            "mlp": (
                "gate:0",
                "up:0",
                "down:1",
            ),
        },
    ]
