# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from .deepseek_v3 import DeepSeekV3QModel
from .glm4_moe import GLM4MoEGPTQ
from .llama import LlamaQModel


class InternLM3QModel(LlamaQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.language_variants.InternLM3Config",
        model_class="gptqmodel.models.ports.native.llama.modeling_llama.LlamaForCausalLM",
    )


class IQuestCoderQModel(LlamaQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.language_variants.IQuestCoderConfig",
        model_class="gptqmodel.models.ports.native.llama.modeling_llama.LlamaForCausalLM",
    )


class Param2MoeQModel(GLM4MoEGPTQ):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    defuser_generic_experts = True
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.language_variants.Param2MoeConfig",
        model_class="gptqmodel.models.ports.native.glm4_moe.modeling_glm4_moe.Glm4MoeForCausalLM",
    )


class SarvamMoEQModel(GLM4MoEGPTQ):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    defuser_generic_experts = True
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.language_variants.SarvamMoEConfig",
        model_class="gptqmodel.models.ports.native.glm4_moe.modeling_glm4_moe.Glm4MoeForCausalLM",
    )


class SarvamMLAQModel(DeepSeekV3QModel):
    TRAITS = frozenset({caps.TRAIT.MOE, caps.TRAIT.MLA, caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    defuser_generic_experts = True
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.language_variants.SarvamMLAConfig",
        model_class="gptqmodel.models.ports.native.deepseek_v3.modeling_deepseek_v3.DeepseekV3ForCausalLM",
    )
