# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepare raw SpeechT5 ASR inputs and delegate transcript tokens to Tokenicer."""

from ..moonshine.processing import MoonshineProcessor
from ..wav2vec2.processing import Wav2Vec2FeatureExtractor
from .configuration import SpeechT5Config


class SpeechT5FeatureExtractor(Wav2Vec2FeatureExtractor):
    audio_model_name = "SpeechT5"

    def __init__(self, return_attention_mask=True, do_normalize=False, **kwargs):
        super().__init__(return_attention_mask=return_attention_mask, do_normalize=do_normalize, **kwargs)


class SpeechT5Processor(MoonshineProcessor):
    config_class = SpeechT5Config
    feature_extractor_class = SpeechT5FeatureExtractor

    def __call__(self, audio=None, text=None, text_target=None, sampling_rate=None, padding=False, return_tensors="pt",
                 **kwargs):
        if text is not None and (audio is not None or text_target is not None):
            raise ValueError("Use text_target for SpeechT5 transcript labels")
        if audio is None and text is None and text_target is None:
            raise ValueError("Supply a SpeechT5 waveform or transcript")
        if audio is None:
            return self.tokenizer(text_target if text is None else text, padding=padding, return_tensors=return_tensors,
                                  **kwargs)
        batch = self.feature_extractor(audio, sampling_rate=sampling_rate, padding=padding,
                                       return_tensors=return_tensors, **kwargs)
        if text_target is not None:
            target = self.tokenizer(text_target, padding=padding, return_tensors=return_tensors, **kwargs)
            if len(target.input_ids) != len(batch.input_values):
                raise ValueError("Supply one transcript per SpeechT5 waveform")
            batch["labels"] = target.input_ids
            if "attention_mask" in target:
                batch["decoder_attention_mask"] = target.attention_mask
        return batch
