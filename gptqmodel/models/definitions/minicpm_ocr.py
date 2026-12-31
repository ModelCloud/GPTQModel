# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from .minicpmv_4_6 import MiniCPMV4_6QModel


class MiniCPMOcrQModel(MiniCPMV4_6QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    fusable = None
    accept_processor_calibration_rows = True
    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.minicpm_ocr.configuration.MiniCPMOcrConfig",
        model_class="gptqmodel.models.ports.minicpm_ocr.modeling.MiniCPMOcrForConditionalGeneration",
        processor_class="gptqmodel.models.ports.native.auto.NativeProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
    )

    @classmethod
    def prepare_inputs_for_conversations(cls, processor, conversations):
        if conversations and isinstance(conversations[0], dict):
            conversations = [conversations]
        return processor.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_dict=True, return_tensors="pt", processor_kwargs={"padding": True},
        )
