# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Plain GPTQ and AWQ for the six UniSpeech encoder linears in each layer."""

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.wav2vec2.checkpoint import checkpoint_key
from .wav2vec2 import Wav2Vec2CTCQModel


class UniSpeechCTCQModel(Wav2Vec2CTCQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.unispeech.configuration.UniSpeechConfig",
        model_class="gptqmodel.models.ports.unispeech.modeling.UniSpeechForCTC",
        processor_class="gptqmodel.models.ports.unispeech.processing.UniSpeechProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    module_tree = ["unispeech", *Wav2Vec2CTCQModel.module_tree[1:]]
