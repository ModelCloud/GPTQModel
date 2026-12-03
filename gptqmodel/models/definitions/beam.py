# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class BeamQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.beam.BeamConfig",
        model_class="gptqmodel.models.ports.beam.BeamForCausalLM",
    )
    # Beam alternates dense and routed feed-forward layers.
    layer_modules_strict = False
    defuser_generic_experts = True
    dynamic_expert_index = "num_experts"
    moe_lifecycle_hooks = GateUpDownMoELifecycleHooks()
    pre_lm_head_norm_module = "model.norm"
    module_tree = ["model", "layers", "#", {
        "input_layernorm": ("input_layernorm:!",),
        "self_attn": ("q_proj:0", "k_proj:0", "v_proj:0", "gate_proj:0", "gate_bias:!",
                      "q_norm:!", "k_norm:!", "o_proj:1"),
        "post_attention_layernorm": ("post_attention_layernorm:!",),
        "pre_feedforward_layernorm": ("pre_feedforward_layernorm:!",),
        "mlp:moe": {"gate": ("gate:!",), "experts": {"#": ("gate_proj:0", "up_proj:0", "down_proj:1")},
                    "": ("gate_proj:0", "up_proj:0", "down_proj:1")},
        "post_feedforward_layernorm": ("post_feedforward_layernorm:!",),
    }]

    def awq_fold_declarations(self, layer):
        return []
