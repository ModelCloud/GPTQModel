# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint settings for UniSpeech CTC."""

from ..wav2vec2.configuration import Wav2Vec2Config


class UniSpeechConfig(Wav2Vec2Config):
    model_type = "unispeech"
    ctc_loss_reduction: str = "mean"
