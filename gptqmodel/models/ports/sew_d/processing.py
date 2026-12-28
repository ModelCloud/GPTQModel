# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Use the released waveform settings and Tokenicer CTC provider."""

from ..wav2vec2.processing import Wav2Vec2Processor
from .configuration import SEWDConfig


class SEWDProcessor(Wav2Vec2Processor):
    config_class = SEWDConfig
