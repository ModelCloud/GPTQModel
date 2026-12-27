# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Waveform settings and Tokenicer transcript assets for the Conformer."""

from ..wav2vec2.processing import Wav2Vec2Processor
from .configuration import Wav2Vec2ConformerConfig


class Wav2Vec2ConformerProcessor(Wav2Vec2Processor):
    config_class = Wav2Vec2ConformerConfig
