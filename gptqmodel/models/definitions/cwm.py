# SPDX-License-Identifier: Apache-2.0
from ..local import LocalModelLoader
from .llama import LlamaQModel


class CwmQModel(LlamaQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.cwm.CwmConfig",
        model_class="gptqmodel.models.ports.cwm.CwmForCausalLM",
    )
    attention_sink_exclusion_methods = ()
