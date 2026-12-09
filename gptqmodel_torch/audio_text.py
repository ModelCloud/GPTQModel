# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared conventions for audio-conditioned language models."""

from torch import nn

from .activations import ACT2FN
from .llava import _ImageTokenDecoder


class _AudioProjector(nn.Module):
    def __init__(self, feature_width, text_width, activation, *, inner_width=None, bias=False):
        super().__init__()
        inner_width = text_width if inner_width is None else inner_width
        self.linear_1 = nn.Linear(feature_width, inner_width, bias=bias)
        self.linear_2 = nn.Linear(inner_width, text_width, bias=bias)
        self.activation = ACT2FN[activation]

    def forward(self, frames):
        return self.linear_2(self.activation(self.linear_1(frames)))


class _AudioTokenDecoder(_ImageTokenDecoder):
    audio_options = frozenset()

    @property
    def processor_options(self):
        return {"input_features"} | self.audio_options

    def forward(
        self, input_ids, position_ids=None, attention_mask=None, cache=None, use_cache=False,
        *, input_features=None, **audio_options,
    ):
        unsupported = audio_options.keys() - self.audio_options
        if unsupported:
            raise TypeError(f"Unsupported audio arguments {sorted(unsupported)}")
        if input_features is None:
            return self._text_forward(
                input_ids, position_ids=position_ids, attention_mask=attention_mask, cache=cache, use_cache=use_cache,
            )
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        features = self.get_audio_features(input_features, **audio_options)
        embeds = self.get_input_embeddings()(input_ids)
        embeds = self.merge_features(embeds, input_ids.eq(self.audio_token_id), features, modality="audio")
        return self._text_forward(
            inputs_embeds=embeds, position_ids=position_ids, attention_mask=attention_mask, cache=cache, use_cache=use_cache,
        )


def normalize_audio_checkpoint(index, family):
    from .checkpoint import rename_checkpoint_prefixes

    aliases = (
        ("language_model.model.", "model.language_model."),
        ("language_model.lm_head.", "lm_head."),
        ("multi_modal_projector.", "model.multi_modal_projector."),
        ("audio_tower.", "model.audio_tower."),
    )
    return rename_checkpoint_prefixes(index, aliases, family)


def suppress_lfm3_speech_tokens(logits, config):
    """Apply LFM3 Omni's explicit text-mode constraints before token selection."""
    forbidden = (
        config.audio_token_id,
        config.audio_out_token_id,
        config.image_token_id,
        config.video_token_id,
        config.mixed_start_token_id,
        config.audio_start_token_id,
    )
    logits[..., list(forbidden)] = float("-inf")
    return logits
