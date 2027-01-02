# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the FLAN-T5 decoder of native InstructBLIP."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.instructblip.checkpoint import checkpoint_key, checkpoint_key_for_lazy_load
from .blip2 import Blip2QModel
from .t5 import T5QModel


class InstructBlipQModel(Blip2QModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.instructblip.configuration.InstructBlipConfig",
        model_class="gptqmodel.models.ports.instructblip.modeling.InstructBlipForConditionalGeneration",
        processor_class="gptqmodel.models.ports.instructblip.processing.InstructBlipProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key_for_lazy_load)
    module_tree = ["language_model", *T5QModel.module_tree]


class InstructBlipFeaturesQModel(InstructBlipQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = replace(InstructBlipQModel.loader, model_class="gptqmodel.models.ports.instructblip.modeling.InstructBlipModel")
    lm_head = "language_model.decoder.norm"


class InstructBlipVideoQModel(InstructBlipQModel):
    TRAITS = frozenset({caps.TRAIT.VISION, caps.TRAIT.VIDEO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.instructblip.configuration.InstructBlipVideoConfig",
        model_class="gptqmodel.models.ports.instructblip.modeling.InstructBlipVideoForConditionalGeneration",
        processor_class="gptqmodel.models.ports.instructblip.processing.InstructBlipVideoProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
