# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from . import LlamaQModel


class MobileLLMQModel(LlamaQModel):
    TRAITS = frozenset({caps.TRAIT.CAUSAL})
    SUPPORTS = caps.SDPA

    fusable = None  # No qualified executor for this definition.

    require_trust_remote_code = False
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.mobilellm.MobileLLMConfig",
        model_class="gptqmodel.models.ports.mobilellm.MobileLLMForCausalLM",
    )

    def pre_quantize(self, module, module_path: str | None = None):
        if self.model.config.pretraining_tp > 1:
            raise ValueError("MobileLLM pretraining_tp > 1 uses dense weight slices; quantization is not qualified")
        return super().pre_quantize(module, module_path=module_path)
