# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import DecoderCheckpointLoader


class MoshiQModel(BaseQModel):
    lazy_checkpoint_aliases = (
        (r"\.up\.", ".fc1."),
        (r"\.down\.", ".fc2."),
    )
    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.moshi.MoshiConfig",
        model_class="gptqmodel.models.ports.moshi.MoshiForCausalLM",
    )
    pre_lm_head_norm_module = "model.norm"
    module_tree = ["model", "layers", "#", {
        "input_layernorm": ("input_layernorm:!:norm",),
        "self_attn": {key: (f"linear:{int(key == 'out')}",) for key in ("q", "k", "v", "out")},
        "post_attention_layernorm": ("post_attention_layernorm:!:norm",),
        "mlp": ("up:0", "down:1"),
    }]

    def awq_fold_declarations(self, layer):
        return []
