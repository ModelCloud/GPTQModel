# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPTQ and plain AWQ for the squeezed encoder's Transformer layers."""

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader, LocalModelLoader
from ..ports.sew.checkpoint import checkpoint_key, encoder_checkpoint_key
from .wav2vec2 import Wav2Vec2CTCQModel, Wav2Vec2ClassificationQModel, Wav2Vec2EncoderQModel


class SEWCTCQModel(Wav2Vec2CTCQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.sew.configuration.SEWConfig",
        model_class="gptqmodel.models.ports.sew.modeling.SEWForCTC",
        processor_class="gptqmodel.models.ports.sew.processing.SEWProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    module_tree = ["sew", *Wav2Vec2CTCQModel.module_tree[1:]]


class SEWEncoderQModel(Wav2Vec2EncoderQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.sew.configuration.SEWConfig",
        model_class="gptqmodel.models.ports.sew.modeling.SEWModel",
        processor_class="gptqmodel.models.ports.wav2vec2.processing.Wav2Vec2AudioProcessor",
        checkpoint_key_for_load=encoder_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(encoder_checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(encoder_checkpoint_key)


class SEWClassificationQModel(Wav2Vec2ClassificationQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class=SEWCTCQModel.loader.config_class,
        model_class="gptqmodel.models.ports.sew.modeling.SEWForSequenceClassification",
        processor_class=SEWEncoderQModel.loader.processor_class,
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    module_tree = SEWCTCQModel.module_tree


def sew_definition(architectures):
    if tuple(architectures or ()) == ("SEWForSequenceClassification",):
        return SEWClassificationQModel
    return SEWEncoderQModel if "SEWModel" in (architectures or ()) else SEWCTCQModel
