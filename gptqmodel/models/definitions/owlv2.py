# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.owlv2.checkpoint import checkpoint_key, encoder_checkpoint_key
from .owlvit import OwlViTQModel, OwlViTTextQModel, OwlViTVisionQModel


class Owlv2QModel(OwlViTQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.owlv2.configuration.Owlv2Config",
        model_class="gptqmodel.models.ports.owlv2.modeling.Owlv2ForObjectDetection",
        processor_class="gptqmodel.models.ports.owlv2.processing.Owlv2Processor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load


class Owlv2VisionQModel(OwlViTVisionQModel):
    TRAITS = frozenset({caps.TRAIT.VISION})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.owlv2.configuration.Owlv2VisionConfig",
        model_class="gptqmodel.models.ports.owlv2.modeling.Owlv2VisionModel",
        processor_class="gptqmodel.models.ports.owlv2.processing.Owlv2VisionProcessor",
        checkpoint_key_for_load=encoder_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(encoder_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load


class Owlv2TextQModel(OwlViTTextQModel):
    TRAITS = frozenset({caps.TRAIT.TEXT})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.owlv2.configuration.Owlv2TextConfig",
        model_class="gptqmodel.models.ports.owlv2.modeling.Owlv2TextModel",
        tokenizer_class=OwlViTTextQModel.loader.tokenizer_class,
        tokenicer_options=OwlViTTextQModel.loader.tokenicer_options,
        checkpoint_key_for_load=encoder_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(encoder_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
