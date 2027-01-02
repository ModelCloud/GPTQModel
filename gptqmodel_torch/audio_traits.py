# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Execution contracts for codebook decoding and speech transcription."""

from enum import Enum, auto


class AudioGeneration(Enum):
    CODEBOOK = auto()
    MELODY_CODEBOOK = auto()
    TRANSDUCER = auto()
    DURATION_TRANSDUCER = auto()

    @property
    def is_music(self) -> bool:
        return self in (AudioGeneration.CODEBOOK, AudioGeneration.MELODY_CODEBOOK)

    @property
    def is_speech(self) -> bool:
        return self in (AudioGeneration.TRANSDUCER, AudioGeneration.DURATION_TRANSDUCER)


def audio_generation(model) -> AudioGeneration | None:
    kind = getattr(model, "audio_generation", None)
    if kind is not None and not isinstance(kind, AudioGeneration):
        raise TypeError("audio_generation must be an AudioGeneration member or None")
    return kind
