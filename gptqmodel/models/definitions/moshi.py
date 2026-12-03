# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import DecoderCheckpointLoader


class MoshiQModel(BaseQModel):
    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.moshi.MoshiConfig",
        model_class="gptqmodel.models.ports.moshi.MoshiForCausalLM",
    )
    pre_lm_head_norm_module = "model.norm"
    module_tree = ["model", "layers", "#", {
        "input_layernorm": ("input_layernorm:!:norm",),
        "self_attn": {key: (f"linear:{int(key == 'o_proj')}",) for key in ("q_proj", "k_proj", "v_proj", "o_proj")},
        "post_attention_layernorm": ("post_attention_layernorm:!:norm",),
        "mlp": ("fc1:0", "fc2:1"),
    }]

    def awq_fold_declarations(self, layer):
        return []
