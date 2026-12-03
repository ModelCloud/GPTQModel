# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader


class DogeQModel(BaseQModel):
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
            "post_attention_residual": ("post_attention_residual:!",),
            "input_layernorm": ("input_layernorm:!",),
            "self_attn:!": ("q_proj:0", "k_proj:0", "v_proj:0", "o_proj:1", "q_norm:!", "k_norm:!", "dt_proj:!"),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            "mlp": ("gate_proj:0", "up_proj:0", "down_proj:1", "router_gate:!", "down_embed:!", "up_embed:!"),
        },
    ]
