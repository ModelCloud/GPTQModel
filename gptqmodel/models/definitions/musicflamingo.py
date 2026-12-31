# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel import capabilities as caps

from ..local import LocalModelLoader
from ..ports.audioflamingo3.checkpoint import checkpoint_key
from .audioflamingo3 import AudioFlamingo3QModel


class MusicFlamingoQModel(AudioFlamingo3QModel):
    TRAITS = frozenset({caps.TRAIT.AUDIO})
    SUPPORTS = caps.SDPA

    loader = LocalModelLoader(
        config_class="gptqmodel.models.ports.musicflamingo.configuration.MusicFlamingoConfig",
        model_class="gptqmodel.models.ports.musicflamingo.modeling.MusicFlamingoForConditionalGeneration",
        processor_class="gptqmodel.models.ports.musicflamingo.processing.MusicFlamingoProcessor",
        tokenizer_class="gptqmodel.models.ports.native.auto.NativeTokenizer",
        checkpoint_key_for_load=checkpoint_key,
    )
    calibration_device_modules = (*AudioFlamingo3QModel.calibration_device_modules, "model.audio_rotary_emb")
