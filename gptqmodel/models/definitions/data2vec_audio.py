# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantize the six Transformer linears per Data2Vec Audio CTC block."""

from gptqmodel import capabilities as caps

from ..local import DecoderCheckpointLoader
from ..ports.wav2vec2.checkpoint import checkpoint_key
from .wav2vec2 import Wav2Vec2CTCQModel


class Data2VecAudioCTCQModel(Wav2Vec2CTCQModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.data2vec_audio.configuration.Data2VecAudioConfig",
        model_class="gptqmodel.models.ports.data2vec_audio.modeling.Data2VecAudioForCTC",
        processor_class="gptqmodel.models.ports.data2vec_audio.processing.Data2VecAudioProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    module_tree = ["data2vec_audio", *Wav2Vec2CTCQModel.module_tree[1:]]
