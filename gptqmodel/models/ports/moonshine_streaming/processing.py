# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Pad raw waveform batches on the published frame boundary."""

from ..moonshine.processing import MoonshineFeatureExtractor, MoonshineProcessor
from .configuration import MoonshineStreamingConfig


class MoonshineStreamingFeatureExtractor(MoonshineFeatureExtractor):
    def __init__(self, pad_to_multiple_of=80, **kwargs):
        super().__init__(**kwargs)
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, audio, *, pad_to_multiple_of=None, **kwargs):
        multiple = self.pad_to_multiple_of if pad_to_multiple_of is None else pad_to_multiple_of
        return super().__call__(audio, pad_to_multiple_of=multiple, **kwargs)


class MoonshineStreamingProcessor(MoonshineProcessor):
    config_class = MoonshineStreamingConfig
    feature_extractor_class = MoonshineStreamingFeatureExtractor
