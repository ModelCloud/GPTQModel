# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..base import BaseQModel
from ..local import LocalModelLoader


class MambaQModel(BaseQModel):
    TRAITS = frozenset({caps.TRAIT.SSM, caps.TRAIT.CAUSAL})
    SUPPORTS = frozenset()

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.mamba_ssm.MambaConfig",
        model_class="gptqmodel.models.ports.mamba_ssm.MambaForCausalLM",
    )
    pre_lm_head_norm_module = "backbone.final_layernorm"
    module_tree = ["backbone", "layers", "#", {
        "norm": ("norm:!",),
        "mixer:!": ("in_proj:0:nosrc", "x_proj:1:nosrc", "out_proj:2:nosrc", "conv1d:!", "dt_proj:!"),
    }]

    def awq_fold_declarations(self, layer):
        # A state-space scan separates the input, state and output projections.
        return []


class Mamba2QModel(MambaQModel):
    TRAITS = frozenset({caps.TRAIT.SSM, caps.TRAIT.CAUSAL})
    SUPPORTS = frozenset()

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.mamba_ssm.Mamba2Config",
        model_class="gptqmodel.models.ports.mamba_ssm.Mamba2ForCausalLM",
    )
    module_tree = ["backbone", "layers", "#", {
        "norm": ("norm:!",),
        "mixer:!": ("in_proj:0:nosrc", "out_proj:1:nosrc", "conv1d:!", "norm:!"),
    }]
