# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen2-Audio with frame-masked acoustic attention and a packed Qwen2 decoder."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .audio_text import normalize_audio_checkpoint
from .checkpoint_metadata import checkpoint_config
from .llama import StandaloneQwen2
from .llava import _activation, _ImageTokenDecoder, _ModalPrefill
from .log_mel_encoder import LogMelEncoder
from .outputs import DecoderOutput
from .qwen_config import qwen2_audio_config
from .qwen_tokenizer import _load_qwen_marker_tokenizer
from .whisper_audio import WhisperWaveformProcessor


_AUDIO_MARKER = "<|AUDIO|>"


def _audio_lengths(feature_attention_mask):
    if feature_attention_mask is None or feature_attention_mask.ndim != 2:
        raise ValueError("Audio features require a [recordings, frames] feature_attention_mask")
    encoded = (feature_attention_mask.long().sum(-1) + 1) // 2
    return encoded, encoded // 2


class Qwen2AudioProcessor:
    """Prepare mono PCM and expand audio markers in one rendered prompt."""

    def __init__(self, tokenizer, waveform, audio_token):
        self.tokenizer = tokenizer
        self.waveform = waveform
        self.audio_token = audio_token

    @classmethod
    def from_checkpoint(cls, directory):
        config = qwen2_audio_config(checkpoint_config(directory))
        token_id = config["audio_token_index"]
        waveform = WhisperWaveformProcessor.from_checkpoint(directory)
        audio = config["audio_config"]
        if waveform.frames != 2 * audio["max_source_positions"] or waveform.filters.size(1) != audio["mel_bins"]:
            raise ValueError("Qwen2-Audio feature extractor dimensions must match the audio encoder")
        tokenizer = _load_qwen_marker_tokenizer(directory, _AUDIO_MARKER, token_id)
        return cls(tokenizer, waveform, token_id)

    def __call__(self, text, *, audio=None, sampling_rate=None, add_special_tokens=True):
        """Return token IDs and model inputs for recordings supplied in prompt order."""
        if not isinstance(text, str):
            raise TypeError("Expected one rendered Qwen2-Audio prompt string")
        parts = text.split(_AUDIO_MARKER)
        result = {}
        counts = []
        device = None
        if audio is not None:
            features = self.waveform(audio, sampling_rate=sampling_rate)
            mask = features["attention_mask"]
            result = {"input_features": features["input_features"], "feature_attention_mask": mask}
            counts = _audio_lengths(mask)[1].tolist()
            device = mask.device
        if len(parts) != len(counts) + 1:
            raise ValueError("Supply one recording per Qwen2-Audio marker, in prompt order")
        text = parts[0] + "".join(_AUDIO_MARKER * count + tail for count, tail in zip(counts, parts[1:], strict=True))
        tokens = self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
        if tokens.count(self.audio_token) != sum(counts):
            raise ValueError("The tokenizer must encode each expanded Qwen2-Audio marker as one token")
        ids = torch.tensor([tokens], device=device, dtype=torch.long)
        return {**result, "input_ids": ids, "attention_mask": torch.ones_like(ids)}


@dataclass
class AudioDecoderOutput(DecoderOutput):
    attention_mask: torch.Tensor | None = None

    def __iter__(self):
        yield from super().__iter__()
        if self.attention_mask is not None:
            yield "attention_mask"

    def __len__(self):
        return super().__len__() + int(self.attention_mask is not None)

    def __getitem__(self, key):
        if key == "attention_mask" and self.attention_mask is not None:
            return self.attention_mask
        return super().__getitem__(key)

    def to_tuple(self):
        base = super().to_tuple()
        return base if self.attention_mask is None else (*base, self.attention_mask)


class _AudioEncoder(LogMelEncoder):
    activation_factory = staticmethod(_activation)

    def forward(self, features, valid_frames):
        x = self.encode_frames(features, valid_frames)
        return self.layer_norm(F.avg_pool1d(x.transpose(1, 2), 2).transpose(1, 2))


def _expand_markers(ids, mask, marker, counts, pad_token):
    markers = ids.eq(marker)
    if int(markers.sum()) != len(counts) or (markers & ~mask.bool()).any():
        raise ValueError("Each unexpanded audio marker must have one recording")
    repeats = torch.ones_like(ids)
    repeats[markers] = counts.to(ids)
    width = int(repeats.sum(-1).max())
    left = True
    if ids.size(0) > 1:
        left_pad = bool((mask[:, 0] == 0).any())
        right_pad = bool((mask[:, -1] == 0).any())
        if left_pad and right_pad:
            raise ValueError("Audio batches must use a consistent padding side")
        left = left_pad or not right_pad
    expanded = ids.new_full((ids.size(0), width), pad_token)
    expanded_mask = mask.new_zeros(expanded.shape)
    for row in range(ids.size(0)):
        valid = mask[row].bool()
        values = torch.repeat_interleave(ids[row, valid], repeats[row, valid])
        start = width - values.numel() if left else 0
        expanded[row, start : start + len(values)] = values
        expanded_mask[row, start : start + len(values)] = 1
    return expanded, expanded_mask


class _AudioPrefill(_ModalPrefill):
    def prepare_prompt(self, tokens, context):
        if context.inputs.get("input_features") is None:
            return tokens
        ids = torch.tensor([tokens], device=self.model.device)
        supplied = context.inputs.get("input_ids")
        if supplied is not None and not torch.equal(torch.as_tensor(supplied, device=ids.device).reshape(1, -1), ids):
            raise ValueError("Processor input_ids differ from the submitted prompt")
        counts = _audio_lengths(context.inputs["feature_attention_mask"])[1]
        if self.model._is_legacy(ids, counts.numel()):
            mask = context.inputs.get("attention_mask", torch.ones_like(ids))
            expanded, mask = _expand_markers(ids, mask, self.model.audio_token, counts, self.model.pad_token)
            context.inputs.update(input_ids=expanded, attention_mask=mask)
            return expanded[0].tolist()
        return tokens


class StandaloneQwen2Audio(_ImageTokenDecoder):
    processor_options = frozenset({"input_features", "feature_attention_mask"})

    def __init__(self, config):
        super().__init__()
        self.config = qwen2_audio_config(config)
        audio = self.config["audio_config"]
        text = self.config["text_config"]
        self.tied_weights = text["tie_word_embeddings"]
        self.audio_token = self.config["audio_token_index"]
        self.pad_token = self.config["pad_token_id"]
        self.model = nn.Module()
        self.model.audio_tower = _AudioEncoder(audio)
        self.model.multi_modal_projector = nn.Module()
        self.model.multi_modal_projector.linear = nn.Linear(audio["d_model"], text["hidden_size"])
        self._attach_decoder(text, StandaloneQwen2)

    @staticmethod
    def normalize_checkpoint_index(index):
        return normalize_audio_checkpoint(index, "Qwen2-Audio")

    def _is_legacy(self, ids, recordings):
        markers = ids.eq(self.audio_token)
        return int(markers.sum()) == recordings and not (markers[:, 1:] & markers[:, :-1]).any()

    def forward(
        self,
        input_ids,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        input_features=None,
        feature_attention_mask=None,
    ):
        if input_features is None or (input_ids.size(1) == 1 and cache is not None and cache.get_seq_length() > 0):
            result = self._text_forward(
                input_ids, position_ids=position_ids, attention_mask=attention_mask, cache=cache, use_cache=use_cache
            )
            return AudioDecoderOutput(result.logits, result.cache, attention_mask)
        encoded, counts = _audio_lengths(feature_attention_mask)
        if feature_attention_mask.shape != (input_features.size(0), input_features.size(-1)):
            raise ValueError("The feature mask must match the number of recordings and frames")
        legacy = self._is_legacy(input_ids, counts.numel())
        if legacy:
            mask = torch.ones_like(input_ids) if attention_mask is None else attention_mask
            input_ids, attention_mask = _expand_markers(input_ids, mask, self.audio_token, counts, self.pad_token)
            position_ids = (attention_mask.long().cumsum(-1) - 1).masked_fill(attention_mask == 0, 1)
        audio = self.model.multi_modal_projector.linear(self.model.audio_tower(input_features, encoded))
        valid = torch.arange(audio.size(1), device=audio.device)[None] < counts[:, None]
        markers = input_ids.eq(self.audio_token)
        if int(valid.sum()) != int(markers.sum()):
            raise ValueError("Audio token count does not match the encoded recordings")
        embeds = self.get_input_embeddings()(input_ids)
        if legacy:
            embeds = embeds.masked_fill(~attention_mask.bool().unsqueeze(-1), 0)
        embeds = embeds.masked_scatter(markers.unsqueeze(-1), audio[valid].to(embeds))
        result = self._text_forward(
            inputs_embeds=embeds,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            use_cache=use_cache,
        )
        return AudioDecoderOutput(result.logits, result.cache, attention_mask)

    def continuous_dispatch(self, **kwargs):
        if self.training:
            raise ValueError("Continuous dispatch requires evaluation mode")
        dispatcher = self._text_dispatch(**kwargs)
        dispatcher.conditional = _AudioPrefill(self)
        return dispatcher
