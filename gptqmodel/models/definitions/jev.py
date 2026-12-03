# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
from ..base import BaseQModel
from ..local import LocalModelLoader
from .gemma4 import Gemma4ForConditionalGenerationGPTQ, Gemma4TextQModel
from .llama import LlamaQModel
from .qwen3_5 import Qwen3_5QModel
from .qwen3_5_text import Qwen3_5TextQModel


class JevQModel(BaseQModel):
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.jev.JevConfig",
        model_class="gptqmodel.models.ports.jev.JevForDecision",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        processor_class="gptqmodel.models.ports.jev.JevProcessor",
    )
    lm_head = "proj"
    layer_modules_strict = False
    module_tree = Qwen3_5TextQModel.module_tree

    @classmethod
    def _model_module_tree(cls, model, quantize_config, detector=None):
        kind = model.config.text_config.model_type
        definition = {
            "llama": LlamaQModel,
            "qwen3_5_text": Qwen3_5TextQModel,
            "qwen3_5": Qwen3_5QModel,
            "gemma4_text": Gemma4TextQModel,
            "gemma4": Gemma4ForConditionalGenerationGPTQ,
        }.get(kind)
        if definition is None:
            raise ValueError(f"No JEV quantization plan for backbone {kind!r}")
        return definition.module_tree
