# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader


class BambaQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.bamba.BambaConfig",
        model_class="gptqmodel.models.ports.bamba.BambaForCausalLM",
    )
    layer_modules_strict = False
    pre_lm_head_norm_module = "model.final_layernorm"
    module_tree = ["model", "layers", "#", {
        "input_layernorm": ("input_layernorm:!",),
        "self_attn": ("q_proj:0", "k_proj:0", "v_proj:0", "o_proj:1"),
        "mamba:!": ("in_proj:0:nosrc", "out_proj:1:nosrc", "conv1d:!", "norm:!"),
        "pre_ff_layernorm": ("pre_ff_layernorm:!",),
        "feed_forward": ("gate_proj:0", "up_proj:0", "down_proj:1"),
    }]

    def awq_fold_declarations(self, layer):
        # Keep the mixer projections independent across the SSM scan.
        return []
