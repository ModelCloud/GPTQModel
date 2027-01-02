# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MusicGen codebook ordering and positions shared by both model loaders."""

import torch
from torch.nn import functional as F

from .audio_traits import AudioGeneration


def musicgen_positions(x, past):
    half = x.shape[-1] // 2
    frequencies = torch.arange(half, device=x.device).float() / (half - 1)
    times = torch.arange(past, past + x.shape[1], device=x.device)
    angles = times[:, None] * 10000.0**(-frequencies)
    embedding = torch.cat([angles.cos(), angles.sin()], dim=-1)
    return F.pad(embedding, (0, x.shape[-1] % 2)).to(x.dtype)


class MusicgenInputPreparation:
    @property
    def codebook_config(self):
        return self.config

    def build_delay_pattern_mask(self, input_ids, pad_token_id, max_length):
        books, channels = self.codebook_config.codebooks, self.codebook_config.audio_channels
        rows, length = input_ids.shape
        if rows % books or books % channels:
            raise ValueError("Codebook rows must form complete audio samples and channel pairs.")
        tracks = books // channels
        pattern = input_ids.new_full((rows, max_length), -1)
        if max_length < 2 * tracks - 1:
            return input_ids, pattern
        for index in range(books):
            delay = index // channels
            pattern[index::books, :delay] = pad_token_id
            available = min(length, max_length - delay)
            pattern[index::books, delay:delay + available] = input_ids[index::books, :available]
            end_padding = tracks - delay - 1
            if end_padding:
                pattern[index::books, -end_padding:] = pad_token_id
        return pattern[:, :length].clone(), pattern

    def prepare_inputs_for_generation(self, input_ids, next_sequence_length=None, cache=None,
                                      attention_mask=None, delay_pattern_mask=None, codebook_guidance=False, **kwargs):
        if delay_pattern_mask is not None:
            fixed = delay_pattern_mask[:, :input_ids.shape[-1]]
            input_ids = torch.where(fixed < 0, input_ids, fixed)
        if next_sequence_length is not None:
            input_ids = input_ids[:, -next_sequence_length:]
        if codebook_guidance:
            input_ids = torch.cat([input_ids, input_ids])
            if attention_mask is not None:
                attention_mask = torch.cat([attention_mask, attention_mask])
        encoder = kwargs.get("encoder_hidden_states")
        encoder_mask = kwargs.get("encoder_attention_mask")
        if self.audio_generation is AudioGeneration.MELODY_CODEBOOK and cache is not None and cache.get_seq_length():
            if attention_mask is not None and encoder is not None:
                prefix = (encoder_mask if encoder_mask is not None else attention_mask.new_ones(encoder.shape[:2]))
                attention_mask = attention_mask.reshape(encoder.shape[0], -1, attention_mask.shape[-1])[:, 0]
                attention_mask = torch.cat((prefix, attention_mask), dim=-1)
            encoder = None
        return {"input_ids": input_ids, "attention_mask": attention_mask, "cache": cache,
                "use_cache": kwargs.get("use_cache", True), "encoder_hidden_states": encoder,
                "encoder_attention_mask": encoder_mask}
