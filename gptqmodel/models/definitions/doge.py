# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace

from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class DogeQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.doge.DogeConfig",
        model_class="gptqmodel.models.ports.doge.DogeForCausalLM",
    )
    fusable = None
    pre_lm_head_norm_module = "model.norm"
    layer_modules_strict = False
    # Keep the value-dependent mask and product-key router at checkpoint precision.
    module_tree = [
        "model", "layers", "#", {
            "input_residual": ("input_residual:!",),
            "post_attn_residual": ("post_attn_residual:!",),
            "input_layernorm": ("input_layernorm:!",),
            "self_attn:!": ("q:0", "k:0", "v:0", "out:1", "q_norm:!", "k_norm:!", "dt_proj:!"),
            "post_attn_layernorm": ("post_attn_layernorm:!",),
            "mlp": ("gate:0", "up:0", "down:1", "router_gate:!", "down_embed:!", "up_embed:!"),
        },
    ]


class DogeClassificationQModel(DogeQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA_FLEX

    loader = replace(
        DogeQModel.loader,
        model_class="gptqmodel.models.ports.doge.DogeForSequenceClassification",
    )
    calibration_inputs = "tensor_kwargs"
    lm_head = "score"
