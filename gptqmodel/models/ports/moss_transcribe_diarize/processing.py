# SPDX-License-Identifier: Apache-2.0
import math

import numpy as np
import torch
from transformers.feature_extraction_utils import BatchFeature
from transformers.processing_utils import ProcessorMixin

from ..native.auto import NativeTokenizer
from ..native.whisper.feature_extraction_whisper import WhisperFeatureExtractor


class MossTranscribeDiarizeFeatureExtractor(WhisperFeatureExtractor):
    def __call__(self, raw_speech, sampling_rate=None, return_tensors=None, **kwargs):
        waves = raw_speech
        if isinstance(waves, (np.ndarray, torch.Tensor)) and waves.ndim == 1:
            waves = [waves]
        elif len(waves) and np.isscalar(waves[0]):
            waves = [waves]
        waveforms = [np.asarray(w, dtype=np.float32) for w in waves]
        if not waveforms or any(w.ndim != 1 or not w.size for w in waveforms):
            raise ValueError("Supply a nonempty mono waveform for each MOSS audio input")
        chunks = [w[start:start+self.n_samples] for w in waveforms for start in range(0, len(w), self.n_samples)]
        computed = super().__call__(chunks, sampling_rate=sampling_rate, padding="max_length",
                                    return_tensors="pt", **{
                                        k: v for k, v in kwargs.items() if k not in ("padding", "return_attention_mask")
                                    })
        chunk_lengths = torch.tensor([math.ceil(len(w) / self.hop_length) for w in chunks])
        frame_mask = torch.arange(computed.input_features.size(-1)) < chunk_lengths[:, None]
        lengths = torch.tensor([len(w) for w in waveforms])
        waveform_mask = torch.arange(int(lengths.max())) < lengths[:, None]
        return BatchFeature({"input_features": computed.input_features, "input_features_mask": frame_mask.int(),
                             "padding_mask": waveform_mask.long()}, tensor_type=return_tensors)


class MossTranscribeDiarizeProcessor(ProcessorMixin):
    def __init__(self, feature_extractor, tokenizer, chat_template=None, audio_token="<|audio_pad|>",
                 audio_bos_token="<|audio_start|>", audio_eos_token="<|audio_end|>",
                 audio_tokens_per_second=12.5, audio_merge_size=4, time_marker_every_seconds=2,
                 enable_time_marker=True, **kwargs):
        self.audio_token = audio_token
        self.audio_token_id = tokenizer.convert_tokens_to_ids(audio_token)
        self.audio_bos_token = audio_bos_token
        self.audio_eos_token = audio_eos_token
        self.audio_tokens_per_second = audio_tokens_per_second
        self.audio_merge_size = audio_merge_size
        self.time_marker_every_seconds = time_marker_every_seconds
        self.enable_time_marker = enable_time_marker
        super().__init__(feature_extractor, tokenizer, chat_template=chat_template, **kwargs)

    @classmethod
    def _resolve_subprocessors(cls, pretrained_model_name_or_path, processor_dict, **kwargs):
        from gptqmodel_torch.tokenization import Tokenicer

        tokenizer = kwargs.pop("tokenizer", None)
        config = kwargs.get("config")
        if tokenizer is None:
            tokenizer = NativeTokenizer.from_pretrained(pretrained_model_name_or_path, **kwargs)
            tokenizer = Tokenicer.load(tokenizer, model_config=config, trust_remote_code=False).tokenizer
        processor_dict.update(
            feature_extractor=MossTranscribeDiarizeFeatureExtractor.from_pretrained(pretrained_model_name_or_path, **kwargs),
            tokenizer=tokenizer,
        )
        return processor_dict, kwargs

    def _audio_tokens(self, count):
        if not self.enable_time_marker or self.time_marker_every_seconds <= 0:
            return self.audio_token * count
        pieces = []
        previous = 0
        seconds = self.time_marker_every_seconds
        while True:
            boundary = previous + int(self.time_marker_every_seconds * self.audio_tokens_per_second)
            if boundary <= previous or boundary > count:
                break
            pieces.extend((self.audio_token * (boundary - previous), str(seconds)))
            previous = boundary
            seconds += self.time_marker_every_seconds
        pieces.append(self.audio_token * (count - previous))
        return "".join(pieces)

    def __call__(self, text=None, audio=None, output_labels=False, **kwargs):
        options = self._merge_kwargs(self.valid_processor_kwargs, tokenizer_init_kwargs=self.tokenizer.init_kwargs,
                                     **kwargs)
        audio_data = {}
        if audio is not None:
            audio_data = self.feature_extractor(audio, **options["audio_kwargs"])
            divisor = self.feature_extractor.hop_length * 2 * self.audio_merge_size
            counts = [(int(n) + divisor - 1) // divisor for n in audio_data["padding_mask"].sum(-1)]
            prompts = [text] if isinstance(text, str) else text
            if prompts is None or sum(prompt.count(self.audio_token) for prompt in prompts) != len(counts):
                raise ValueError("Supply one audio placeholder for each waveform")
            expanded = []
            lengths = iter(counts)
            for prompt in prompts:
                parts = prompt.split(self.audio_token)
                result = [parts[0]]
                for suffix in parts[1:]:
                    result.extend((self._audio_tokens(next(lengths)), suffix))
                expanded.append("".join(result))
            text = expanded
        encoded = self.tokenizer(text, **options["text_kwargs"])
        if output_labels:
            labels = torch.as_tensor(encoded["input_ids"]).clone()
            excluded = torch.as_tensor(encoded["attention_mask"]) == 0
            for marker in (self.audio_token, self.audio_bos_token, self.audio_eos_token):
                excluded |= labels == self.tokenizer.convert_tokens_to_ids(marker)
            encoded["labels"] = labels.masked_fill(excluded, -100)
        return BatchFeature({**encoded, **audio_data})
