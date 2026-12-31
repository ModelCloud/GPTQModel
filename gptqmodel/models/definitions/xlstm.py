# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class xLSTMQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = frozenset()

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.xlstm.xLSTMConfig",
        model_class="gptqmodel.models.ports.xlstm.xLSTMForCausalLM",
    )
    pre_lm_head_norm_module = "backbone.out_norm"
    layer_modules_strict = False
    module_tree = ["backbone", "blocks", "#", {
        "norm_mlstm": ("norm_mlstm:!",),
        "mlstm_layer": ("q:0", "k:0", "v:0", "ogate_preact:0", "fused_qkv_opreact:0", "igate_preact:!",
                        "fgate_preact:!", "ifgate_preact:!", "multihead_norm:!", "out_proj:1"),
        "norm_ffn": ("norm_ffn:!",),
        "mlp": ("proj_up_gate:0", "proj_up:0", "proj_up_gate_z:0", "proj_down:1"),
    }]

    def awq_fold_declarations(self, layer):
        # Exponential memory gates retain the precision of the source checkpoint.
        return []
