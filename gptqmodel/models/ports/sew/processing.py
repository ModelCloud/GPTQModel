# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Load published waveform settings and a Tokenicer CTC tokenizer."""

from ..wav2vec2.processing import Wav2Vec2Processor
from .configuration import SEWConfig


class SEWProcessor(Wav2Vec2Processor):
    config_class = SEWConfig
