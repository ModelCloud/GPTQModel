# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen2.5-Omni Thinker with prepared audio, image and video inputs."""

import math

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .activations import ACT2FN
from .checkpoint import rename_checkpoint_prefixes
from .llama import _positive_float, _positive_int
from .llava import _ImageTokenDecoder
from .log_mel_encoder import _AudioLayer, log_mel_convolutions, log_mel_frames
from .qwen2_vl import (
    _WINDOWED_VISION_DEFAULTS,
    _cached_media_delta,
    _merged_coordinates,
    _store_media_delta,
    _Text,
    _text_config,
    _Vision,
    _VisualPrefill,
)


class _ChunkedAudioEncoder(nn.Module):
    def __init__(self, config, text_width):
        super().__init__()
        settings = {
            "d_model": 1280, "encoder_ffn_dim": 5120, "encoder_attention_heads": 20, "encoder_layers": 32,
            "num_mel_bins": 128, "n_window": 100, "max_source_positions": 1500, "activation_function": "gelu",
            "output_dim": text_width, **config,
        }
        width = _positive_int(settings["d_model"], "audio d_model")
        if (
            width < 4 or width % 2 or settings["output_dim"] != text_width
            or settings.get("model_type") not in (None, "qwen2_5_omni_audio_encoder")
        ):
            raise ValueError("Qwen2.5-Omni requires its chunked audio encoder and the text output width")
        self.window = _positive_int(settings["n_window"], "audio n_window")
        self.max_positions = _positive_int(settings["max_source_positions"], "audio max_source_positions")
        if self.window > self.max_positions:
            raise ValueError("Audio chunks exceed the sinusoidal position table")
        self.conv1, self.conv2 = log_mel_convolutions(settings["num_mel_bins"], width)
        self.layers = nn.ModuleList(
            _AudioLayer(settings, ACT2FN[settings["activation_function"]], clamp_overflow_only=False)
            for _ in range(settings["encoder_layers"])
        )
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Linear(width, text_width)
        self.audio_bos_eos_token = nn.Embedding(2, text_width)

    def forward(self, recordings):
        sizes = [(frames.size(0) + 1) // 2 for frames in recordings]
        chunks = [chunk for frames in recordings for chunk in frames.split(2 * self.window)]
        chunk_lengths = [chunk.size(0) for chunk in chunks]
        padded = pad_sequence(chunks, batch_first=True).transpose(1, 2)
        x = log_mel_frames(padded.to(self.conv1.weight), self.conv1, self.conv2, frame_lengths=chunk_lengths)
        frame_index = torch.arange(x.size(1), device=x.device)
        half_width = x.size(-1) // 2
        inverse = (-math.log(10000.0) / (half_width - 1) * torch.arange(half_width, device=x.device)).exp()
        phase = frame_index[:, None] * inverse
        x = x + torch.cat((phase.sin(), phase.cos()), dim=-1).to(x)
        encoded_lengths = x.new_tensor(chunk_lengths, dtype=torch.long).add(1).div(2, rounding_mode="floor")
        valid = frame_index[None] < encoded_lengths[:, None]
        for layer in self.layers:
            x = layer(x, valid[:, None, None])
        pairs = torch.cat([rows[:rows.size(0) // 2 * 2].reshape(-1, 2, x.size(-1))
                           for rows in x[valid].split(sizes)])
        pooled = (pairs[:, 0] + pairs[:, 1]) * 0.5
        return self.proj(self.ln_post(pooled))


_THINKER_CHECKPOINT = (
    ("thinker.model.language_model.", "model.language_model."),
    ("thinker.model.visual.", "model.visual."),
    ("thinker.model.audio_tower.", "model.audio_tower."),
    ("thinker.model.", "model.language_model."),
    ("thinker.visual.", "model.visual."),
    ("thinker.audio_tower.", "model.audio_tower."),
    ("thinker.lm_head.", "lm_head."),
)


class StandaloneQwen25Omni(_ImageTokenDecoder):
    family = "qwen2_5_omni"
    prefill_class = _VisualPrefill
    processor_options = frozenset({
        "pixel_values", "image_grid_thw", "pixel_values_videos", "video_grid_thw", "video_second_per_grid",
        "input_features", "feature_attention_mask", "audio_feature_lengths",
    })
    auxiliary_tensor_prefixes = ("talker.", "token2wav.")

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None, [], ["Qwen2_5OmniModel"], ["Qwen2_5OmniForConditionalGeneration"],
        ):
            raise ValueError("Expected a Qwen2.5-Omni checkpoint")
        self.config = config.copy()
        thinker = config["thinker_config"]
        raw_text = thinker["text_config"]
        raw_vision = thinker["vision_config"]
        text = _text_config({"text_config": raw_text, "quantization_config": config.get("quantization_config")},
                            self.family)
        text["rms_norm_eps"] = raw_text.get("rms_norm_eps", 1e-6)
        self.tied_weights = bool(text.get("tie_word_embeddings", False))
        self.audio_token = thinker.get("audio_token_id", thinker.get("audio_token_index", 151646))
        self.image_token = thinker.get("image_token_id", thinker.get("image_token_index", 151655))
        self.video_token = thinker.get("video_token_id", thinker.get("video_token_index", 151656))
        self.audio_start = thinker.get("audio_start_token_id", 151647)
        self.audio_end = thinker.get("audio_end_token_id", 151648)
        self.vision_start = thinker.get("vision_start_token_id", 151652)
        self.vision_end = thinker.get("vision_end_token_id", 151653)
        markers = (self.audio_token, self.image_token, self.video_token, self.audio_start, self.audio_end,
                   self.vision_start, self.vision_end)
        if len(set(markers)) != len(markers) or any(
            type(token) is not int or not 0 <= token < text["vocab_size"] for token in markers
        ):
            raise ValueError("Qwen2.5-Omni marker IDs must be distinct tokens in the text vocabulary")
        self.ticks_per_second = _positive_float(thinker.get("position_id_per_seconds", 25), "position_id_per_seconds")
        width = text["hidden_size"]
        vision = {**_WINDOWED_VISION_DEFAULTS, **raw_vision, "out_hidden_size": raw_vision.get("out_hidden_size", width)}
        if vision["out_hidden_size"] != width or vision.get("model_type") not in (None, "qwen2_5_omni_vision_encoder"):
            raise ValueError("Qwen2.5-Omni requires its windowed vision encoder and the text output width")
        self.model = nn.Module()
        self.model.visual = _Vision(vision, True, split_qkv=True)
        self.model.audio_tower = _ChunkedAudioEncoder(thinker["audio_config"], width)
        self._attach_decoder(text, _Text)

    @staticmethod
    def normalize_checkpoint_index(index):
        return rename_checkpoint_prefixes(index, _THINKER_CHECKPOINT, "Qwen2.5-Omni")

    @staticmethod
    def checkpoint_export_key(name):
        for original, local in _THINKER_CHECKPOINT[3:]:
            if name.startswith(local):
                return original + name[len(local):]
        return name

    def _audio_recordings(self, features, mask, lengths):
        tower = self.model.audio_tower
        if features.ndim != 3 or features.size(1) != tower.conv1.in_channels or not features.size(0):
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
        if (actual < 3).any() or (lengths is not None and not torch.equal(lengths, actual)):
            raise ValueError("Audio requires at least three valid frames per recording and matching lengths and mask")
        return features.transpose(1, 2)[mask].split(actual.tolist()), ((actual + 1) // 4).tolist()

    def _positions(self, ids, mask, image_grid, video_grid, seconds, audio_counts):
        images = iter(image_grid.tolist() if image_grid is not None else ())
        videos = iter(video_grid.tolist() if video_grid is not None else ())
        intervals = iter(seconds if seconds is not None else ())
        recordings = iter(audio_counts)
        merge = self.model.visual.merge
        positions = ids.new_ones(3, *ids.shape)
        deltas = []

        def visual_coords(token):
            is_video = token == self.video_token
            grid = next(videos if is_video else images, None)
            if grid is None:
                raise ValueError("Missing grid for a visual placeholder")
            frames, height, width = grid
            interval = _positive_float(float(next(intervals, 1.0)), "video_second_per_grid") if is_video else 1.0
            ticks = (torch.arange(frames, device=ids.device) * interval * self.ticks_per_second).long()
            return _merged_coordinates(ticks, height, width, merge)

        def sequence(count):
            return torch.arange(count, device=ids.device).expand(3, -1)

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
                    mixed = ids.new_empty((3, count))
                    mixed[:, video], mixed[:, ~video] = coords, sequence(audio_count)
                    coords = mixed
                elif media != [marker] * count:
                    raise ValueError("Media placeholder count must match the supplied recording or grid")
                end = begin + count + len(footer)
                if prompt[begin + count:end] != footer:
                    raise ValueError("Invalid media end markers")
                prefix = sequence(start - cursor + 1) + position
                parts.append(prefix)
                if combined:
                    parts.append(prefix[:, -1:])
                position += prefix.size(1)
                parts.append(coords + position)
                position += int((coords[:, -1] if combined else coords).max()) + 1
                parts.append(ids.new_full((3, len(footer)), position))
                position += 1
                cursor = end
            parts.append(sequence(len(prompt) - cursor) + position)
            values = torch.cat(parts, dim=-1)
            positions[:, row, valid] = values
            deltas.append(int(values.max()) + 1 - ids.size(1) if values.numel() else -ids.size(1))
        if any(next(source, None) is not None for source in (images, videos, intervals, recordings)):
            raise ValueError("Media grids, timings and recordings must match prompt segments")
        return positions, ids.new_tensor(deltas)[:, None]

    def forward(
        self, input_ids, position_ids=None, attention_mask=None, cache=None, use_cache=False, *,
        pixel_values=None, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None,
        video_second_per_grid=None, input_features=None, feature_attention_mask=None, audio_feature_lengths=None,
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
        delta = _cached_media_delta(cache)
        offset = cache.get_seq_length() if cache is not None else 0
        if media and offset:
            raise ValueError("Qwen2.5-Omni media belongs in the initial prefill")
        embeds = None
        if media:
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
            for kind, token, pixels, grid in visual_inputs:
                if pixels is not None:
                    features = self.model.visual(pixels, grid)
                    embeds = self.merge_features(embeds, input_ids == token, features, modality=kind)
            natural_positions, delta = self._positions(
                input_ids, attention_mask, image_grid_thw, video_grid_thw, video_second_per_grid, audio_counts,
            )
            if position_ids is None:
                position_ids = natural_positions
        elif position_ids is None and delta is not None:
            position_ids = offset + torch.arange(input_ids.size(1), device=input_ids.device) + delta
        result = self._text_forward(
            None if media else input_ids, position_ids=position_ids, attention_mask=attention_mask,
            cache=cache, use_cache=use_cache, inputs_embeds=embeds,
        )
        if media and result.cache is not None:
            _store_media_delta(result.cache, delta)
        return result
