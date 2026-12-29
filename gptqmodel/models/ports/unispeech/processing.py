# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Load UniSpeech waveforms and Tokenicer CTC vocabulary assets."""

from ..wav2vec2.processing import Wav2Vec2Processor
from .configuration import UniSpeechConfig


class UniSpeechProcessor(Wav2Vec2Processor):
    config_class = UniSpeechConfig
