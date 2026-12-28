# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Load Data2Vec waveform preprocessing and Tokenicer CTC assets."""

from ..wav2vec2.processing import Wav2Vec2Processor
from .configuration import Data2VecAudioConfig


class Data2VecAudioProcessor(Wav2Vec2Processor):
    config_class = Data2VecAudioConfig

    def __call__(self, audio=None, text=None, padding=True, return_tensors="pt", **kwargs):
        # The released composite processor uses its saved tokenizer mask
        # preference for audio. Direct feature extraction retains its own default.
        if audio is not None and "return_attention_mask" in self.tokenizer.init_kwargs:
            kwargs.setdefault("return_attention_mask", self.tokenizer.init_kwargs["return_attention_mask"])
        return super().__call__(audio=audio, text=text, padding=padding, return_tensors=return_tensors, **kwargs)
