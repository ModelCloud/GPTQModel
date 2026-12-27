# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Load the waveform settings and shared Tokenicer CTC vocabulary for HuBERT."""

from ..wav2vec2.processing import Wav2Vec2Processor
from .configuration import HubertConfig


class HubertProcessor(Wav2Vec2Processor):
    config_class = HubertConfig
