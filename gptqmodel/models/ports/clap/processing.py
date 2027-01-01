# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch
from tokenicer.compat.tokenization.legacy_roberta import RobertaTokenizer

from ..runtime import BatchFeature, ProcessorMixin, SequenceFeatureExtractor
from ..runtime.audio_utils import make_list_of_audio_chat_template, mel_filter_bank, spectrogram, window_function


class ClapFeatureExtractor(SequenceFeatureExtractor):
    model_input_names = ["input_features", "is_longer"]

    def __init__(self, feature_size=64, sampling_rate=48000, padding_value=0.0, truncation="rand_trunc",
                 padding="repeatpad", **kwargs):
        super().__init__(feature_size=feature_size, sampling_rate=sampling_rate, padding_value=padding_value, **kwargs)
        self.truncation = truncation
        self.padding = padding
        if sampling_rate != 48000 or feature_size != 64:
            raise ValueError("CLAP requires 48 kHz audio and 64 mel bins")

    def __call__(self, audio, *, sampling_rate=None, return_tensors="pt", padding=None):
        if padding is None or padding is True:
            padding = self.padding
        if padding not in ("pad", "repeat", "repeatpad"):
            raise ValueError("CLAP padding must be pad, repeat or repeatpad")
        if sampling_rate not in (None, 48000):
            raise ValueError("CLAP expects 48000 Hz audio")
        signals = list(audio) if getattr(audio, "ndim", None) == 2 else make_list_of_audio_chat_template(audio)
        if not signals:
            raise ValueError("CLAP requires at least one waveform")
        fused = self.truncation == "fusion"
        filters = mel_filter_bank(513, 64, 50, 14000, 48000, norm=None if fused else "slaney",
                                  mel_scale="htk" if fused else "slaney")
        features = []
        longer = []
        for signal in signals:
            if isinstance(signal, torch.Tensor):
                signal = signal.detach().cpu().float().numpy()
            signal = np.asarray(signal, dtype=np.float64)
            if signal.ndim != 1 or not signal.size or (not fused and signal.size > 480000):
                raise ValueError("Supply nonempty mono audio (up to ten seconds for unfused CLAP)")
            if signal.size < 480000:
                if padding == "repeat":
                    signal = np.resize(signal, 480000)
                else:
                    if padding == "repeatpad":
                        signal = np.tile(signal, 480000 // signal.size)
                    signal = np.pad(signal, (0, 480000 - signal.size))
            mel = spectrogram(signal, window_function(1024, "hann"), 1024, 480,
                              power=2.0, mel_filters=filters, log_mel="dB").T
            longer.append(len(mel) > 1001)
            if longer[-1]:
                starts = np.array_split(np.arange(len(mel) - 1000), 3)
                crops = [mel[i:i + 1001] for i in (np.random.choice(part) if len(part) else 0 for part in starts)]
                overview = torch.nn.functional.interpolate(torch.from_numpy(mel)[None, None],
                                                            size=(1001, 64), mode="bilinear", align_corners=False)
                features.append(np.stack([overview[0, 0].numpy(), *crops]))
            else:
                features.append(np.stack([mel] * (4 if fused else 1)))
        if fused and not any(longer):
            longer[np.random.randint(len(longer))] = True
        return BatchFeature({"input_features": np.stack(features),
                             "is_longer": np.array(longer)[:, None]}, tensor_type=return_tensors)


class ClapProcessor(ProcessorMixin):
    model_input_names = ["input_features", "is_longer", "input_ids", "attention_mask"]

    def __init__(self, feature_extractor, tokenizer):
        super().__init__(feature_extractor=feature_extractor, tokenizer=tokenizer)

    @classmethod
    def load(cls, src, config=None, tokenizer=None, **kwargs):
        if tokenizer is None:
            tokenizer = RobertaTokenizer.load(src, **kwargs)
        return cls(ClapFeatureExtractor.load(src, **kwargs), tokenizer)

    def save(self, dst, **kwargs):
        self.feature_extractor.save(dst, **kwargs)
        return self.tokenizer.save(dst, **kwargs)

    def __call__(self, audio=None, text=None, *, sampling_rate=None, return_tensors="pt", padding=True, **kwargs):
        if audio is None:
            return self.tokenizer(text, padding=padding, return_tensors=return_tensors, **kwargs)
        audio_padding = padding if padding in ("pad", "repeat", "repeatpad") else None
        inputs = self.feature_extractor(audio, sampling_rate=sampling_rate, return_tensors=return_tensors,
                                        padding=audio_padding)
        if audio_padding is not None:
            padding = True
        if text is not None:
            inputs.update(self.tokenizer(text, padding=padding, return_tensors=return_tensors, **kwargs))
        return inputs
