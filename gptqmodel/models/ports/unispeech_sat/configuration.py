# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""UniSpeech-SAT acoustic checkpoint configuration."""

from ..wav2vec2.configuration import Wav2Vec2Config


class UniSpeechSatConfig(Wav2Vec2Config):
    model_type = "unispeech-sat"
    ctc_loss_reduction: str = "mean"
