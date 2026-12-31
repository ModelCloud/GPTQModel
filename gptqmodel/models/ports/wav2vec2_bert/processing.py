# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Connect the shared acoustic features to Tokenicer's transcript tokenizer."""

from ..audio_processing import AudioFeatureProcessor
from ..moonshine.processing import MoonshineProcessor
from ..seamless_m4t.processing import SeamlessM4TFeatureExtractor
from .configuration import Wav2Vec2BertConfig


class Wav2Vec2BertProcessor(MoonshineProcessor):
    config_class = Wav2Vec2BertConfig
    feature_extractor_class = SeamlessM4TFeatureExtractor
    model_input_names = SeamlessM4TFeatureExtractor.model_input_names


class Wav2Vec2BertAudioProcessor(AudioFeatureProcessor):
    feature_extractor_class = SeamlessM4TFeatureExtractor
