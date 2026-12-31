# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class BambaQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.bamba.BambaConfig",
        model_class="gptqmodel.models.ports.bamba.BambaForCausalLM",
    )
    layer_modules_strict = False
    pre_lm_head_norm_module = "model.final_layernorm"
    module_tree = ["model", "layers", "#", {
        "input_layernorm": ("input_layernorm:!",),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "mamba:!": ("in_proj:0:nosrc", "out_proj:1:nosrc", "conv1d:!", "norm:!"),
        "pre_ff_layernorm": ("pre_ff_layernorm:!",),
        "mlp": ("gate:0", "up:0", "down:1"),
    }]

    def awq_fold_declarations(self, layer):
        # Keep the mixer projections independent across the SSM scan.
        return []
