# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Waveform processing for audio heads without a transcript tokenizer."""

from .runtime import ProcessorMixin


class AudioFeatureProcessor(ProcessorMixin):
    feature_extractor_class = None

    def __init__(self, feature_extractor):
        super().__init__(feature_extractor=feature_extractor)

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        return cls(cls.feature_extractor_class.load(src, **kwargs))

    def save(self, dst, **kwargs):
        return self.feature_extractor.save(dst, **kwargs)

    def __call__(self, audio, **kwargs):
        return self.feature_extractor(audio, **kwargs)
