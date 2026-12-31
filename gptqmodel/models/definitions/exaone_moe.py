# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from .glm4_moe import GLM4MoEGPTQ


class ExaoneMoeQModel(GLM4MoEGPTQ):
    """Dense MLPs and shared/routed sparse blocks all use gated SwiGLU projections."""
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH


    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.exaone_moe.ExaoneMoeConfig",
        model_class="gptqmodel.models.ports.exaone_moe.ExaoneMoeForCausalLM",
    )
    fusable = None
    defuser_generic_experts = True
    dynamic_expert_index = "num_experts"
    out_of_model_tensors = {}
