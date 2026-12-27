# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Plain GPTQ and AWQ for UniSpeech-SAT CTC encoder projections."""

from ..local import DecoderCheckpointLoader
from ..ports.wav2vec2.checkpoint import checkpoint_key
from .wav2vec2 import Wav2Vec2CTCQModel


class UniSpeechSatCTCQModel(Wav2Vec2CTCQModel):
    loader = DecoderCheckpointLoader(
        config_class="gptqmodel.models.ports.unispeech_sat.configuration.UniSpeechSatConfig",
        model_class="gptqmodel.models.ports.unispeech_sat.modeling.UniSpeechSatForCTC",
        processor_class="gptqmodel.models.ports.unispeech_sat.processing.UniSpeechSatProcessor",
        checkpoint_key_for_load=checkpoint_key,
    )
    module_tree = ["unispeech_sat", *Wav2Vec2CTCQModel.module_tree[1:]]
