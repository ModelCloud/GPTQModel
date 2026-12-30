# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint settings for HuBERT CTC and sequence classification."""

from ..wav2vec2.configuration import Wav2Vec2Config


class HubertConfig(Wav2Vec2Config):
    model_type = "hubert"
