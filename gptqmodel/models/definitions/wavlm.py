# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPTQ and plain AWQ for the WavLM acoustic encoder."""

from dataclasses import replace

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader, LocalModelLoader
from ..ports.wavlm.checkpoint import checkpoint_key, encoder_checkpoint_key
from .wav2vec2 import Wav2Vec2CTCQModel, Wav2Vec2EncoderQModel


class WavLMCTCQModel(Wav2Vec2CTCQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.EAGER

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.wavlm.configuration.WavLMConfig",
        model_class="gptqmodel.models.ports.wavlm.modeling.WavLMForCTC",
        processor_class="gptqmodel.models.ports.wavlm.processing.WavLMProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(checkpoint_key)
    module_tree = ["wavlm", "encoder", "layers", "#", {
        "self_attn_layer_norm:!": (),
        "self_attn.relative_position_gate:!": (),
        "self_attn.relative_position_gate.projection:!": (),
        "self_attn": ("q:0", "k:0", "v:0", "out:1"),
        "final_layernorm:!": (),
        "mlp": ("up:2", "down:3"),
    }]


class WavLMXVectorQModel(WavLMCTCQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.EAGER

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.wavlm.configuration.WavLMConfig",
        model_class="gptqmodel.models.ports.wavlm.modeling.WavLMForXVector",
        processor_class="gptqmodel.models.ports.wav2vec2.processing.Wav2Vec2AudioProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    require_load_tokenizer = False
    modality = []
    lm_head = "classifier"


class WavLMSequenceClassificationQModel(WavLMXVectorQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.EAGER

    loader = replace(
        WavLMXVectorQModel.loader,
        model_class="gptqmodel.models.ports.wavlm.modeling.WavLMForSequenceClassification",
    )


class WavLMFrameClassificationQModel(WavLMXVectorQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.EAGER

    loader = replace(
        WavLMXVectorQModel.loader,
        model_class="gptqmodel.models.ports.wavlm.modeling.WavLMForAudioFrameClassification",
    )


class WavLMEncoderQModel(Wav2Vec2EncoderQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.EAGER

    loader = replace(
        WavLMXVectorQModel.loader,
        model_class="gptqmodel.models.ports.wavlm.modeling.WavLMModel",
        checkpoint_key_for_load=encoder_checkpoint_key,
    )
    checkpoint_key_for_load = staticmethod(encoder_checkpoint_key)
    checkpoint_key_for_lazy_load = staticmethod(encoder_checkpoint_key)
    module_tree = WavLMCTCQModel.module_tree[1:]


def wavlm_definition(architectures):
    if "WavLMModel" in (architectures or ()):
        return WavLMEncoderQModel
    if "WavLMForSequenceClassification" in (architectures or ()):
        return WavLMSequenceClassificationQModel
    if "WavLMForAudioFrameClassification" in (architectures or ()):
        return WavLMFrameClassificationQModel
    if "WavLMForXVector" in (architectures or ()):
        return WavLMXVectorQModel
    return WavLMCTCQModel
