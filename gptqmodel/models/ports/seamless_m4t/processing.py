# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Kaldi log-mel features and Tokenicer text for native SeamlessM4T v1."""

import numpy as np

from ..moonshine.processing import MoonshineProcessor
from ..speech_to_text.processing import Speech2TextFeatureExtractor
from .configuration import SeamlessM4TConfig


class SeamlessM4TFeatureExtractor(Speech2TextFeatureExtractor):
    def __init__(self, stride=2, do_ceptral_normalize=False, **kwargs):
        super().__init__(do_ceptral_normalize=do_ceptral_normalize, **kwargs)
        if stride < 1:
            raise ValueError("SeamlessM4T feature stride must be positive")
        self.stride = stride

    def __call__(self, audio, *, do_normalize_per_mel_bins=True, pad_to_multiple_of=None,
                 return_attention_mask=None, return_tensors="pt", **kwargs):
        batch = super().__call__(
            audio, pad_to_multiple_of=self.stride if pad_to_multiple_of is None else pad_to_multiple_of,
            return_attention_mask=True, return_tensors=None, **kwargs,
        )
        stacked, masks = [], []
        for features, mask in zip(batch.input_features, batch.attention_mask, strict=True):
            features = np.asarray(features, dtype=np.float32)
            mask = np.asarray(mask, dtype=np.int32)
            frames = len(features) // self.stride
            if not frames:
                raise ValueError("SeamlessM4T requires enough audio for a stacked feature frame")
            if do_normalize_per_mel_bins:
                keep = mask.astype(bool)
                selected = np.asfortranarray(features[keep])
                if len(selected) > 1:
                    features[keep] = (selected - selected.mean(axis=0)) / np.sqrt(selected.var(axis=0, ddof=1) + 1e-7)
                else:
                    features[keep] = 0.0
            end = frames * self.stride
            stacked.append(features[:end].reshape(frames, self.stride * self.num_mel_bins))
            masks.append(mask[self.stride - 1:end:self.stride])
        batch["input_features"] = stacked
        if self.return_attention_mask if return_attention_mask is None else return_attention_mask:
            batch["attention_mask"] = masks
        else:
            batch.pop("attention_mask", None)
        return batch.convert_to_tensors(return_tensors)


class SeamlessM4TProcessor(MoonshineProcessor):
    config_class = SeamlessM4TConfig
    feature_extractor_class = SeamlessM4TFeatureExtractor
    model_input_names = SeamlessM4TFeatureExtractor.model_input_names

    def __call__(self, audio=None, text=None, *, audios=None, **kwargs):
        if audio is not None and audios is not None:
            raise ValueError("Supply one audio argument")
        return super().__call__(audio=audio if audios is None else audios, text=text, **kwargs)
