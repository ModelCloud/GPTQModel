# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize Idefics2's Mistral decoder with the vision and Perceiver weights kept dense."""

from gptqmodel import capabilities as caps
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

from ..local import LocalModelLoader
from .smolvlm import SmolVLMQModel


class Idefics2QModel(SmolVLMQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA_FLEX | caps.FLASH

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.native.idefics2.configuration_idefics2.Idefics2Config",
        model_class="gptqmodel.models.ports.native.idefics2.modeling_idefics2.Idefics2ForConditionalGeneration",
        processor_class="gptqmodel.models.ports.idefics2.processing.Idefics2Processor",
        tokenizer_class="gptqmodel.models.ports.idefics2.processing.LlamaTokenizer",
        # Use the released LlamaTokenizer's Metaspace behavior around image tokens.
        tokenicer_options=(("prefer_serialized_tokenizer", False),),
        checkpoint_key_for_load=canonicalize_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(canonicalize_checkpoint_key)
    checkpoint_key_for_lazy_load = canonicalize_checkpoint_key
    require_pkgs = []
    fusable = None
    accept_processor_calibration_rows = True

    def awq_fold_declarations(self, layer):
        return []
