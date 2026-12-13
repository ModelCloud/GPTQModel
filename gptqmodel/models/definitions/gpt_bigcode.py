# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from ..base import BaseQModel
from ..local import LocalModelLoader


class GptBigCodeQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.auto.NativeConfig",
        model_class="gptqmodel.models.ports.native.auto.NativeForCausalLM",
    )

    pre_lm_head_norm_module = "transformer.final_layernorm"

    module_tree = [
        "transformer",
        "h",
        "#",
        {
            "input_layernorm": ("input_layernorm:!",),
            "self_attn": ("fused_qkv:0", "out:1"),
            "ln_cross_attn": ("ln_cross_attn:!",),
            # Text calibration has no separate encoder states for these projections.
            "crossattention": ("q:!", "fused_qkv:!", "out:!"),
            "post_attention_layernorm": ("post_attention_layernorm:!",),
            # GELU between the two projections is not positively homogeneous.
            "mlp": ("up:0:nosrc", "down:1"),
        }
    ]
