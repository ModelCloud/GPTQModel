# SPDX-License-Identifier: Apache-2.0
from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from .llama import LlamaQModel


class CwmQModel(LlamaQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA_FLEX | caps.CONDITIONAL_FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.cwm.CwmConfig",
        model_class="gptqmodel.models.ports.cwm.CwmForCausalLM",
    )
    attention_sink_exclusion_methods = ()
