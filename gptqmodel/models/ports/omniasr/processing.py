# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import numpy as np
import torch

from ..native.parakeet.tokenization_parakeet import ParakeetTokenizer
from ..runtime import BatchFeature, ProcessorMixin, SequenceFeatureExtractor
from .languages import LANGUAGE_HINTS
from .tokenization_omniasr import TokenizersBackend, load_owned_provider


def _mask_label_padding(ids, mask):
    if isinstance(ids, torch.Tensor):
        return ids.masked_fill(mask == 0, -100)
    if isinstance(ids, np.ndarray):
        return np.where(mask, ids, -100)
    if not ids or isinstance(ids[0], int):
        return [token if valid else -100 for token, valid in zip(ids, mask, strict=True)]
    return [_mask_label_padding(row, flags) for row, flags in zip(ids, mask, strict=True)]


class OmniASRFeatureExtractor(SequenceFeatureExtractor):
    model_input_names = ["input_values", "padding_mask"]

    def __init__(self, feature_size=1, sampling_rate=16000, padding_value=0.0,
                 return_attention_mask=True, do_normalize=True, **kwargs):
        super().__init__(feature_size=feature_size, sampling_rate=sampling_rate, padding_value=padding_value,
                         return_attention_mask=return_attention_mask, **kwargs)
        self.do_normalize = do_normalize

    def __call__(self, audio, sampling_rate=None, padding=True, max_length=None, truncation=False,
                 return_attention_mask=True, return_tensors="pt", **kwargs):
        if sampling_rate is not None and sampling_rate != self.sampling_rate:
            raise ValueError(f"Expected audio sampled at {self.sampling_rate} Hz, got {sampling_rate}")
        batch = audio if isinstance(audio, (list, tuple)) and len(audio) and not np.isscalar(audio[0]) else [audio]
        signals = []
        for waveform in batch:
            if isinstance(waveform, torch.Tensor):
                waveform = waveform.detach().cpu().numpy()
            signal = np.asarray(waveform, dtype=np.float32)
            if signal.ndim == 2 and 1 in signal.shape:
                signal = signal.reshape(-1)
            if signal.ndim != 1 or not signal.size:
                raise ValueError("Expected a nonempty mono audio waveform")
            if truncation and max_length is not None:
                signal = signal[:max_length]
            if self.do_normalize:
                signal = (signal - signal.mean()) / np.sqrt(signal.var() + 1e-5)
            signals.append(signal)

        padded = self.pad({"input_values": signals}, padding=padding, max_length=max_length,
                          return_attention_mask=return_attention_mask, return_tensors=None, **kwargs)
        data = {"input_values": [x[None, :] for x in padded.input_values]}
        if return_attention_mask:
            data["padding_mask"] = [np.asarray(x, dtype=np.int32) for x in padded.attention_mask]
        return BatchFeature(data, tensor_type=return_tensors)


class _SpeechProcessor(ProcessorMixin):
    tokenizer_type = TokenizersBackend

    @classmethod
    def _resolve_subprocessors(cls, src, processor_dict, *, backend=None, **kwargs):
        kwargs.pop("config", None)
        kwargs.pop("trust_remote_code", None)
        kwargs.pop("code_revision", None)
        tokenizer = kwargs.pop("tokenizer", None)
        if tokenizer is None:
            from gptqmodel_torch.tokenization import Tokenicer

            if cls.tokenizer_type is TokenizersBackend:
                tokenizer = load_owned_provider(src, **kwargs)
            else:
                tokenizer = Tokenicer.load_provider(
                    cls.tokenizer_type, src, **kwargs
                )
            tokenizer = Tokenicer.load(tokenizer, trust_remote_code=False).tokenizer
        processor_dict["tokenizer"] = tokenizer
        feature_config = processor_dict.get("feature_extractor", {})
        processor_dict["feature_extractor"] = OmniASRFeatureExtractor.from_dict(feature_config)
        return processor_dict, kwargs


class OmniASRCTCProcessor(_SpeechProcessor):
    # Preserve the checkpoint's Fuse decoder when loading the serialized CTC graph.
    tokenizer_type = ParakeetTokenizer

    def __init__(self, feature_extractor, tokenizer):
        super().__init__(feature_extractor, tokenizer)

    def __call__(self, audio, text=None, **kwargs):
        options = self._merge_kwargs(tokenizer_init_kwargs=self.tokenizer.init_kwargs, **kwargs)
        batch = self.feature_extractor(audio, **options["audio_kwargs"])
        if text is not None:
            encoding = self.tokenizer(text, **options["text_kwargs"])
            mask = encoding.get("attention_mask")
            batch["labels"] = encoding.input_ids if mask is None else _mask_label_padding(encoding.input_ids, mask)
        return batch

    @property
    def model_input_names(self):
        return [*self.feature_extractor.model_input_names, "labels"]

    def decode(self, *args, **kwargs):
        kwargs.setdefault("group_tokens", True)
        return self.tokenizer.decode(*args, **kwargs)

    def batch_decode(self, *args, **kwargs):
        kwargs.setdefault("group_tokens", True)
        return self.tokenizer.batch_decode(*args, **kwargs)


class OmniASRProcessor(_SpeechProcessor):
    def __init__(self, feature_extractor, tokenizer, chat_template=None, audio_token="<extra_id_1>",
                 conv_kernel=None, conv_stride=None):
        super().__init__(feature_extractor, tokenizer, chat_template=chat_template)
        self.audio_token = audio_token
        self.audio_token_id = tokenizer.convert_tokens_to_ids(audio_token)
        self.conv_kernel = list(conv_kernel or (10, 3, 3, 3, 3, 2, 2))
        self.conv_stride = list(conv_stride or (5, 2, 2, 2, 2, 2, 2))

    def replace_audio_token(self, audio_inputs, audio_idx, **kwargs):
        length = int(audio_inputs["padding_mask"][audio_idx].sum())
        for kernel, stride in zip(self.conv_kernel, self.conv_stride, strict=True):
            length = (length - kernel) // stride + 1
        return self.audio_token * max(0, length)

    def __call__(self, audio=None, text=None, output_labels=False, **kwargs):
        if audio is None and text is None:
            raise ValueError("Provide audio, text, or both")
        kwargs.setdefault("return_tensors", "pt")
        batch = super().__call__(audio=audio, text=text, **kwargs)
        if output_labels and "input_ids" in batch:
            batch["labels"] = _mask_label_padding(batch.input_ids, batch.attention_mask)
        return batch

    def apply_chat_template(self, conversation, *args, **kwargs):
        # Resolve ISO aliases before the checkpoint template formats its language token.
        # Copy only message payloads we edit; input arrays and the caller's messages stay reusable.
        batched = bool(conversation) and isinstance(conversation[0], (list, tuple))
        dialogs = conversation if batched else [conversation]
        normalized = []
        for dialog in dialogs:
            messages = []
            for message in dialog:
                content = message.get("content")
                if isinstance(content, list):
                    content = [self._language_item(item) if item.get("type") == "language" else item for item in content]
                    message = {**message, "content": content}
                messages.append(message)
            normalized.append(messages)
        return super().apply_chat_template(normalized if batched else normalized[0], *args, **kwargs)

    def _language_item(self, item):
        hint = item.get("language") or "auto"
        code = LANGUAGE_HINTS.get(hint.lower(), hint.lower())
        if "<|lang:" + code + "|>" not in self.tokenizer.get_added_vocab():
            raise ValueError(f"Unknown transcription language {hint!r}")
        return {**item, "language": code}

    def apply_transcription_request(self, audio, language=None, tokenize=True, **kwargs):
        batch = list(audio) if isinstance(audio, (list, tuple)) and len(audio) and not isinstance(audio[0], (float, int)) else [audio]
        hints = language if isinstance(language, (list, tuple)) else [language] * len(batch)
        conversations = []
        for clip, hint in zip(batch, hints, strict=True):
            item = {"type": "audio", "audio": clip}
            conversations.append([{"role": "user", "content": [item, {"type": "language", "language": hint}]}])
        if tokenize:
            kwargs.setdefault("return_dict", True)
            kwargs.setdefault("return_tensors", "pt")
            kwargs.setdefault("padding", True)
        return self.apply_chat_template(conversations, tokenize=tokenize, **kwargs)
