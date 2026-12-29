# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Load UniSpeech-SAT waveform settings and Tokenicer CTC assets."""

from ..wav2vec2.processing import Wav2Vec2Processor
from .configuration import UniSpeechSatConfig


class UniSpeechSatProcessor(Wav2Vec2Processor):
    config_class = UniSpeechSatConfig
