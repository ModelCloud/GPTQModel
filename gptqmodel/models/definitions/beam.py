# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader
from ..moe_lifecycle import GateUpDownMoELifecycleHooks


class BeamQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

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
        "self_attn": ("q:0", "k:0", "v:0", "gate:0", "gate_bias:!",
                      "q_norm:!", "k_norm:!", "out:1"),
        "post_attn_layernorm": ("post_attn_layernorm:!",),
        "pre_feedforward_layernorm": ("pre_feedforward_layernorm:!",),
        "mlp:moe": {"router": ("router:!",), "experts": {"#": ("gate:0", "up:0", "down:1")},
                    "": ("gate:0", "up:0", "down:1")},
        "post_feedforward_layernorm": ("post_feedforward_layernorm:!",),
    }]

    def awq_fold_declarations(self, layer):
        return []
