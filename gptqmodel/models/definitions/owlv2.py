# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.owlv2.checkpoint import checkpoint_key, vision_checkpoint_key
from .owlvit import OwlViTQModel, OwlViTVisionQModel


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
        checkpoint_key_for_load=vision_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(vision_checkpoint_key)
    checkpoint_key_for_lazy_load = checkpoint_key_for_load
