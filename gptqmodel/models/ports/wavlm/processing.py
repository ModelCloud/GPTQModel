# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Load WavLM waveform settings and the Tokenicer CTC provider."""

from ..wav2vec2.processing import Wav2Vec2Processor
from .configuration import WavLMConfig


class WavLMProcessor(Wav2Vec2Processor):
    config_class = WavLMConfig
