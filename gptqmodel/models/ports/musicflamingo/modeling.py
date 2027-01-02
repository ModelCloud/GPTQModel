# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Music Flamingo inserts timestamp-rotated acoustic frames into a text prompt."""

from math import tau

import torch
from torch.nn import functional as F

from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.nn import rotate_pairs
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..audioflamingo3.modeling import AudioFlamingo3ForConditionalGeneration, AudioFlamingo3Model
from ..rotary import INTERLEAVED, RotaryEmbedding, default_rope_frequencies
from .configuration import MusicFlamingoConfig


class MusicFlamingoRotaryEmbedding(RotaryEmbedding):
    layout = INTERLEAVED
    output_dtype = torch.float32

    def compute_frequencies(self, device=None):
        return default_rope_frequencies(self.config, device)


def _clip_window_indices(audio_token_mask, lengths):
    """Number each nonempty window relative to its contiguous prompt audio span."""
    edges = F.pad(audio_token_mask, (1, 1), value=False).diff(dim=-1)
    boundaries = torch.where(edges)[1].reshape(-1, 2)
    clip_ends = (boundaries[:, 1] - boundaries[:, 0]).cumsum(0)
    nonempty = lengths > 0
    window_lengths = lengths[nonempty]
    window_ends = window_lengths.cumsum(0)
    if clip_ends.numel() == 0 or window_ends.numel() == 0 or clip_ends[-1] != window_ends[-1]:
        raise ValueError("Music Flamingo audio token count must match the pooled frames")

    owners = torch.searchsorted(clip_ends, window_ends)
    clip_starts = F.pad(clip_ends[:-1], (1, 0))
    if (window_ends - window_lengths < clip_starts[owners]).any():
        raise ValueError("A Music Flamingo audio window cannot cross prompt audio spans")

    first_windows = torch.searchsorted(owners, owners)
    indices = torch.zeros_like(lengths)
    indices[nonempty] = torch.arange(owners.numel(), device=lengths.device) - first_windows
    return indices


class MusicFlamingoModel(AudioFlamingo3Model):
    config_class = MusicFlamingoConfig

    def __init__(self, config):
        super().__init__(config)
        self.audio_rotary_emb = MusicFlamingoRotaryEmbedding(config)

    def _get_audio_features_for_prompt(self, input_features, input_ids, inputs_embeds, **kwargs):
        markers = self._audio_placeholder_mask(input_ids, inputs_embeds)
        return self.get_audio_features(input_features, special_audio_mask=markers.unsqueeze(-1), **kwargs)

    def get_audio_features(self, input_features, input_features_mask, input_ids=None, special_audio_mask=None, **kwargs):
        if special_audio_mask is not None:
            if special_audio_mask.ndim != 3 or not special_audio_mask.size(-1):
                raise ValueError("Music Flamingo requires a batched audio placeholder mask")
            markers = special_audio_mask[..., 0]
        elif input_ids is not None:
            markers = input_ids.eq(self.config.audio_token_id)
        else:
            raise ValueError("Music Flamingo audio features require prompt tokens or a placeholder mask")
        if markers.ndim != 2:
            raise ValueError("Music Flamingo requires batched prompt tokens")
        return super().get_audio_features(input_features, input_features_mask, audio_token_mask=markers, **kwargs)

    def _prepare_audio_frames(self, frames, lengths, audio_token_mask):
        window_indices = _clip_window_indices(audio_token_mask.to(device=frames.device, dtype=torch.bool), lengths)
        pooled_width = frames.size(1)
        frame_indices = torch.arange(pooled_width, device=frames.device, dtype=torch.float32)
        frame_step = self.config.audio_frame_step * 4
        seconds = window_indices[:, None] * pooled_width * frame_step + frame_indices * frame_step

        # Each frame carries a clip-relative window coordinate and a position
        # inside that window. The absolute time modulates both rotary phases.
        limit = self.config.max_position_embeddings
        window_axis = (window_indices[:, None] / limit).expand_as(seconds)
        time_axis = (frame_indices / limit * tau).expand_as(seconds)
        positions = torch.stack((window_axis, time_axis), dim=-1)
        cos, sin = self.audio_rotary_emb(frames, positions, phase_scale=(-seconds * tau)[..., None, None])
        cos, sin = cos.flatten(-2), sin.flatten(-2)

        width = cos.size(-1)
        dtype = torch.float32 if frames.device.type == "mps" else torch.float64
        rotated = rotate_pairs(frames[..., :width].to(dtype), sin[..., ::2].to(dtype), cos[..., ::2].to(dtype))
        return torch.cat((rotated.to(frames.dtype), frames[..., width:]), dim=-1)


class MusicFlamingoForConditionalGeneration(AudioFlamingo3ForConditionalGeneration):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True)
    text_traits = PAGED_TEXT
    config_class = MusicFlamingoConfig
    model_class = MusicFlamingoModel
