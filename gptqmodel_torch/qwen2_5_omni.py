# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen2.5-Omni Thinker with prepared audio, image and video inputs."""

import torch
from torch import nn

from .activations import ACT2FN
from .attention_keys import default_checkpoint_attention_key
from .checkpoint import rename_checkpoint_prefixes
from .checkpoint_keys import default_checkpoint_leaf
from .llama import _positive_float
from .llava import _ImageTokenDecoder
from .log_mel_encoder import _AudioLayer, audio_sinusoids, chunk_log_mel_frames, log_mel_convolutions, log_mel_frames
from .qwen2_vl import (
    _cached_media_delta,
    _merged_coordinates,
    _store_media_delta,
    _Text,
    _Vision,
    _VisualPrefill,
)
from .qwen3_vl_ops import merge_deepstack
from .qwen_config import qwen25_omni_config


class _ChunkedAudioEncoder(nn.Module):
    minimum_frames = 3

    def __init__(self, config, text_width):
        super().__init__()
        width = config["d_model"]
        self.num_mel_bins = config["mel_bins"]
        self.audio_window = config["audio_window"]
        self.conv1, self.conv2 = log_mel_convolutions(config["mel_bins"], width)
        self.layers = nn.ModuleList(
            _AudioLayer(config, ACT2FN[config["activation_function"]], clamp_overflow_only=False)
            for _ in range(config["layers_hidden"])
        )
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Linear(width, text_width)
        self.audio_bos_eos_token = nn.Embedding(2, text_width)

    def forward(self, recordings):
        sizes = [(frames.size(0) + 1) // 2 for frames in recordings]
        padded, chunk_lengths = chunk_log_mel_frames(recordings, self.audio_window.chunk_frames)
        x = log_mel_frames(padded.to(self.conv1.weight), self.conv1, self.conv2, frame_lengths=chunk_lengths)
        frame_index = torch.arange(x.size(1), device=x.device)
        x = x + audio_sinusoids(x.size(1), x.size(-1), x.device).to(x)
        encoded_lengths = x.new_tensor(chunk_lengths, dtype=torch.long).add(1).div(2, rounding_mode="floor")
        valid = frame_index[None] < encoded_lengths[:, None]
        for layer in self.layers:
            x = layer(x, valid[:, None, None])
        pairs = torch.cat([rows[:rows.size(0) // 2 * 2].reshape(-1, 2, x.size(-1))
                           for rows in x[valid].split(sizes)])
        pooled = (pairs[:, 0] + pairs[:, 1]) * 0.5
        return self.proj(self.ln_post(pooled))

    def token_counts(self, lengths):
        return [(length + 1) // 4 for length in lengths]


_THINKER_CHECKPOINT = (
    ("thinker.model.language_model.", "model.language_model."),
    ("thinker.model.visual.", "model.visual."),
    ("thinker.model.audio_tower.", "model.audio_tower."),
    ("thinker.model.", "model.language_model."),
    ("thinker.visual.", "model.visual."),
    ("thinker.audio_tower.", "model.audio_tower."),
    ("thinker.lm_head.", "lm_head."),
)
_AUDIO_EXPORT_SEGMENTS = (
    (".self_attn.q.", ".self_attn.q_proj."),
    (".self_attn.k.", ".self_attn.k_proj."),
    (".self_attn.v.", ".self_attn.v_proj."),
    (".self_attn.out.", ".self_attn.out_proj."),
    (".up.", ".fc1."),
    (".down.", ".fc2."),
    (".final_layernorm.", ".final_layer_norm."),
)
_VISION_EXPORT_SEGMENTS = (
    (".self_attn.fused_qkv.", ".attn.qkv."),
    (".self_attn.", ".attn."),
    (".mlp.gate.", ".mlp.gate_proj."),
    (".mlp.up.", ".mlp.up_proj."),
    (".mlp.down.", ".mlp.down_proj."),
    (".input_layernorm.", ".norm1."),
    (".post_attention_layernorm.", ".norm2."),
)


def _rewrite_segments(name, replacements):
    for source, target in replacements:
        name = name.replace(source, target)
    return name


class _OmniThinker(_ImageTokenDecoder):
    family = "qwen2_5_omni"
    prefill_class = _VisualPrefill
    configuration = staticmethod(qwen25_omni_config)
    text_class = _Text
    audio_class = _ChunkedAudioEncoder
    fractional_positions = False
    processor_options = frozenset({
        "pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw", "video_second_per_grid",
        "input_features", "feature_attention_mask", "audio_feature_lengths",
    })
    auxiliary_tensor_prefixes = ("talker.", "token2wav.")

    def __init__(self, config):
        super().__init__()
        self.config = self.configuration(config)
        thinker = self.config["thinker_config"]
        text = thinker["text_config"]
        self.tied_weights = bool(text["tie_word_embeddings"])
        self.audio_token = thinker["audio_token_id"]
        self.image_token = thinker["image_token_id"]
        self.video_token = thinker["video_token_id"]
        self.audio_start = thinker["audio_start_token_id"]
        self.audio_end = thinker["audio_end_token_id"]
        self.vision_start = thinker["vision_start_token_id"]
        self.vision_end = thinker["vision_end_token_id"]
        self.ticks_per_second = thinker["position_id_per_seconds"]
        self.model = nn.Module()
        self.model.visual = self.make_vision(thinker["vision_config"])
        self.model.audio_tower = self.audio_class(thinker["audio_config"], text["hidden_size"])
        self._attach_decoder(text, self.text_class)

    def make_vision(self, config):
        return _Vision(config, True, split_qkv=True)

    def _visual_features(self, pixels, grid):
        return self.model.visual(pixels, grid), ()

    def normalize_checkpoint_index(self, index):
        return rename_checkpoint_prefixes(index, _THINKER_CHECKPOINT, self.family)

    @staticmethod
    def checkpoint_export_key(name):
        if name.startswith("model.language_model."):
            mapped = default_checkpoint_leaf(default_checkpoint_attention_key(name))
            mapped = mapped.replace(".mlp.router.", ".mlp.gate.")
            return "thinker.model." + mapped[len("model.language_model."):]
        if name.startswith("model.audio_tower."):
            return "thinker.audio_tower." + _rewrite_segments(
                name[len("model.audio_tower."):], _AUDIO_EXPORT_SEGMENTS,
            )
        if name.startswith("model.visual."):
            return "thinker.visual." + _rewrite_segments(
                name[len("model.visual."):], _VISION_EXPORT_SEGMENTS,
            )
        if name.startswith("lm_head."):
            return "thinker." + name
        return name

    def _audio_recordings(self, features, mask, lengths):
        tower = self.model.audio_tower
        if features.ndim != 3 or features.size(1) != tower.num_mel_bins or not features.size(0):
            raise ValueError("input_features must have shape [recordings, mel_bins, frames]")
        expected = (features.size(0), features.size(2))
        if lengths is not None:
            if lengths.shape != (features.size(0),) or lengths.dtype not in (torch.int32, torch.int64):
                raise ValueError("audio_feature_lengths must give one integer length per recording")
            lengths = lengths.to(features.device)
        if mask is None:
            if lengths is None:
                lengths = torch.full((features.size(0),), features.size(2), device=features.device)
            indexes = torch.arange(features.size(2), device=features.device)
            mask = indexes[None] < lengths[:, None]
        elif mask.shape != expected:
            raise ValueError("feature_attention_mask must match the recordings and frames")
        mask = mask.to(device=features.device, dtype=torch.bool)
        actual = mask.sum(-1)
        if (actual < tower.minimum_frames).any() or (lengths is not None and not torch.equal(lengths, actual)):
            raise ValueError(f"Audio requires at least {tower.minimum_frames} valid frames and matching lengths and mask")
        sizes = actual.tolist()
        return features.transpose(1, 2)[mask].split(sizes), tower.token_counts(sizes)

    def _positions(self, ids, mask, image_grid, video_grid, seconds, audio_counts, *, use_audio_in_video=None):
        images = iter(image_grid.tolist() if image_grid is not None else ())
        videos = iter(video_grid.tolist() if video_grid is not None else ())
        intervals = iter(seconds if seconds is not None else ())
        recordings = iter(audio_counts)
        merge = self.model.visual.merge
        newer = self.fractional_positions
        dtype = torch.float32 if newer else ids.dtype
        positions = ids.new_full((3, *ids.shape), 0 if newer else 1, dtype=dtype)
        deltas = []

        def visual_coords(token):
            is_video = token == self.video_token
            grid = next(videos if is_video else images, None)
            if grid is None:
                raise ValueError("Missing grid for a visual placeholder")
            frames, height, width = grid
            interval = _positive_float(float(next(intervals, 1.0)), "video_second_per_grid") if is_video else 1.0
            ticks = torch.arange(frames, device=ids.device) * interval * self.ticks_per_second
            if not newer:
                ticks = ticks.long()
            return _merged_coordinates(ticks, height, width, merge)

        def sequence(count):
            return torch.arange(count, device=ids.device, dtype=dtype).expand(3, -1)

        for row, source in enumerate(ids):
            valid = torch.ones_like(source, dtype=torch.bool) if mask is None else mask[row].bool()
            prompt = source[valid].tolist()
            parts, cursor, position = [], 0, 0
            for start, token in enumerate(prompt):
                if start < cursor or token not in (self.audio_start, self.vision_start):
                    continue
                if start + 1 >= len(prompt):
                    raise ValueError("A media start marker must precede placeholders")
                following = prompt[start + 1]
                combined = token == self.vision_start and following == self.audio_start
                if combined and use_audio_in_video is False:
                    raise ValueError("Nested audio and video markers require use_audio_in_video")
                has_audio = combined or token == self.audio_start
                audio_count = next(recordings, None) if has_audio else None
                if has_audio and audio_count is None:
                    raise ValueError("Missing recording for an audio placeholder")
                header, footer = (2, [self.audio_end, self.vision_end]) if combined else (
                    1, [self.audio_end if has_audio else self.vision_end],
                )
                marker = self.video_token if combined else self.audio_token if has_audio else following
                if marker not in (self.audio_token, self.image_token, self.video_token):
                    raise ValueError("Invalid media placeholder token")
                coords = sequence(audio_count) if marker == self.audio_token else visual_coords(marker)
                begin = start + header
                count = coords.size(1) + (audio_count if combined else 0)
                media = prompt[begin:begin + count]
                if combined:
                    video = torch.tensor([token == self.video_token for token in media], device=ids.device)
                    if media.count(self.audio_token) != audio_count or media.count(self.video_token) != coords.size(1):
                        raise ValueError("Combined audio and video placeholders must match the recording and grid")
                    audio_positions = sequence(audio_count)
                    if newer:
                        order = torch.cat((coords[0], audio_positions[0])).argsort(stable=True)
                        if not torch.equal(video, order < coords.size(1)):
                            raise ValueError("Combined audio and video placeholders must follow their time order")
                        coords = torch.cat((coords, audio_positions), dim=1)[:, order]
                    else:
                        mixed = positions.new_empty((3, count))
                        mixed[:, video], mixed[:, ~video] = coords, audio_positions
                        coords = mixed
                elif media != [marker] * count:
                    raise ValueError("Media placeholder count must match the supplied recording or grid")
                end = begin + count + len(footer)
                if prompt[begin + count:end] != footer:
                    raise ValueError("Invalid media end markers")
                prefix = sequence(start - cursor + 1) + position
                parts.append(prefix)
                if combined:
                    parts.append(prefix[:, -1:] + int(newer))
                position += prefix.size(1) + int(combined and newer)
                parts.append(coords + position)
                position += (coords[:, -1] if combined else coords).max().item() + 1
                parts.append(position + (sequence(len(footer)) if newer else positions.new_zeros(3, len(footer))))
                position += len(footer) if newer else 1
                cursor = end
            parts.append(sequence(len(prompt) - cursor) + position)
            values = torch.cat(parts, dim=-1)
            positions[:, row, valid] = values
            deltas.append(values.max().item() + 1 - ids.size(1) if values.numel() else -ids.size(1))
        if any(next(source, None) is not None for source in (images, videos, intervals, recordings)):
            raise ValueError("Media grids, timings and recordings must match prompt segments")
        return positions, positions.new_tensor(deltas)[:, None]

    def _prepare_media(
        self, input_ids, attention_mask, offset=0, *,
        pixel_values=None, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None,
        video_second_per_grid=None, input_features=None, feature_attention_mask=None, audio_feature_lengths=None,
        use_audio_in_video=None,
    ):
        visual_inputs = (
            ("image", self.image_token, pixel_values, image_grid_thw),
            ("video", self.video_token, pixel_values_videos, video_grid_thw),
        )
        for _, _, pixels, grid in visual_inputs:
            if (pixels is None) != (grid is None):
                raise ValueError("Each visual input requires both patches and a grid")
            if grid is not None and grid.dtype not in (torch.int32, torch.int64):
                raise ValueError("Visual grids must contain integer dimensions")
        if video_second_per_grid is not None and video_grid_thw is None:
            raise ValueError("Video timings require a video grid")
        if input_features is None and (feature_attention_mask is not None or audio_feature_lengths is not None):
            raise ValueError("Audio masks and lengths require input_features")
        media = input_features is not None or image_grid_thw is not None or video_grid_thw is not None
        if not media:
            return None, None, None, {}
        if offset:
            raise ValueError("Qwen Omni media belongs in the initial prefill")
        if input_ids.ndim != 2 or (attention_mask is not None and attention_mask.shape != input_ids.shape):
            raise ValueError("Media requires token IDs and an optional matching 2-D attention mask")
        audio_counts = ()
        embeds = self.get_input_embeddings()(input_ids)
        if input_features is not None:
            recordings, audio_counts = self._audio_recordings(
                input_features, feature_attention_mask, audio_feature_lengths,
            )
            audio = self.model.audio_tower(recordings)
            embeds = self.merge_features(embeds, input_ids == self.audio_token, audio, modality="audio")
        deepstack, decoder_inputs = {}, {}
        for kind, token, pixels, grid in visual_inputs:
            if pixels is not None:
                features, levels = self._visual_features(pixels, grid)
                slots = input_ids == token
                embeds = self.merge_features(embeds, slots, features, modality=kind)
                if levels:
                    deepstack[kind] = (slots, levels)
        if deepstack:
            active, levels = merge_deepstack(embeds, deepstack)
            decoder_inputs.update(visual_pos_masks=active, deepstack_visual_embeds=levels)
        positions, delta = self._positions(
            input_ids, attention_mask, image_grid_thw, video_grid_thw, video_second_per_grid, audio_counts,
            use_audio_in_video=use_audio_in_video,
        )
        return embeds, positions, delta, decoder_inputs

    def forward(self, input_ids, position_ids=None, attention_mask=None, cache=None, use_cache=False, **media):
        offset = cache.get_seq_length() if cache is not None else 0
        embeds, positions, delta, decoder_inputs = self._prepare_media(input_ids, attention_mask, offset, **media)
        if position_ids is None:
            position_ids = positions
            if positions is None and (cached_delta := _cached_media_delta(cache)) is not None:
                position_ids = offset + torch.arange(input_ids.size(1), device=input_ids.device) + cached_delta
        result = self._text_forward(
            input_ids if embeds is None else None, position_ids=position_ids, attention_mask=attention_mask,
            cache=cache, use_cache=use_cache, inputs_embeds=embeds, **decoder_inputs,
        )
        if delta is not None and result.cache is not None:
            _store_media_delta(result.cache, delta)
        return result


class StandaloneQwen25Omni(_OmniThinker):
    """Qwen2.5-Omni text generation with prepared media."""
