# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader


class RecurrentGemmaQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.recurrent_gemma.RecurrentGemmaConfig",
        model_class="gptqmodel.models.ports.recurrent_gemma.RecurrentGemmaForCausalLM",
    )
    pre_lm_head_norm_module = "model.final_norm"
    layer_modules_strict = False
    module_tree = ["model", "layers", "#", {
        "temporal_pre_norm": ("temporal_pre_norm:!",),
        "temporal_block": ("linear_x:0", "linear_y:0", "linear_out:1", "conv_1d:!", "rg_lru:!",
                           "q_proj:0", "k_proj:0", "v_proj:0", "o_proj:1", "rotary_emb:!"),
        "channel_pre_norm": ("channel_pre_norm:!",),
        "mlp_block": ("gate_proj:0", "up_proj:0", "down_proj:1"),
    }]

    def awq_fold_declarations(self, layer):
        # Keep offsets in the Gemma norms and diagonal RG-LRU gates in source precision.
        return []
