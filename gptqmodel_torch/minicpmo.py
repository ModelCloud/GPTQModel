# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepared MiniCPM-o image, video, and audio inputs for packed text generation."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .llama import StandaloneQwen2, StandaloneQwen3, _positive_int
from .log_mel_encoder import LogMelEncoder, log_mel_frames
from .minicpmv import StandaloneMiniCPMV, prompt_media_indices


_AUDIO_DEFAULTS = {
    "d_model": 1024, "encoder_ffn_dim": 4096, "encoder_attention_heads": 16, "layers_hidden": 24,
    "max_source_positions": 1500, "mel_bins": 80, "activation_function": "gelu",
}


class _ScaledText:
    def embed(self, input_ids):
        embedding = super().embed(input_ids)
        scale = self.config.get("scale_emb", 1.0)
        return embedding if scale == 1.0 else embedding * scale


class _MiniCPMOQwen2(_ScaledText, StandaloneQwen2):
    pass


class _MiniCPMOQwen3(_ScaledText, StandaloneQwen3):
    pass


class _AcousticEncoder(LogMelEncoder):
    def forward(self, input_features, lengths=None, chunk_frames=0):
        hidden = log_mel_frames(input_features.to(self.conv1.weight), self.conv1, self.conv2)
        positions = torch.arange(hidden.size(1), device=hidden.device)
        hidden = hidden + self.embed_positions.weight[:hidden.size(1)]
        mask = None
        if chunk_frames > 0:
            chunks = positions // chunk_frames
            mask = chunks[None, :] <= chunks[:, None]
        if lengths is not None:
            # The published processor passes original Mel lengths to the encoded key mask.
            keys = positions[None, None, None] < lengths[:, None, None, None]
            mask = keys if mask is None else keys & mask
        return self.layer_norm(self.encode_hidden(hidden, mask))


class _AudioProjector(nn.Module):
    def __init__(self, in_width, out_width):
        super().__init__()
        self.linear1 = nn.Linear(in_width, out_width)
        self.linear2 = nn.Linear(out_width, out_width)

    def forward(self, x):
        return self.linear2(F.relu(self.linear1(x)))


def _present(rows):
    return rows is not None and any(len(row) for row in rows)


class StandaloneMiniCPMO(StandaloneMiniCPMV):
    family = "minicpmo"
    checkpoint_architecture = "MiniCPMO"
    decoder_classes = {2.6: _MiniCPMOQwen2, 4.5: _MiniCPMOQwen3}
    version_error = "Standalone MiniCPM-o requires version 2.6 or 4.5"
    auxiliary_tensor_prefixes = ("tts.",)
    vision_options = frozenset({
        "tgt_sizes", "image_bound", "image_sizes", "audio_features", "audio_feature_lens", "audio_bounds", "spk_bounds",
    })

    def __init__(self, config):
        super().__init__(config)
        self.apm = None
        if config.get("init_audio", True):
            released_audio = config.get("audio_config") or {}
            audio = _AUDIO_DEFAULTS | released_audio
            # Whisper-style configs publish ``num_mel_bins``/``encoder_layers``.
            audio["mel_bins"] = released_audio.get(
                "mel_bins", released_audio.get("num_mel_bins", _AUDIO_DEFAULTS["mel_bins"])
            )
            audio["layers_hidden"] = released_audio.get(
                "layers_hidden", released_audio.get("encoder_layers", _AUDIO_DEFAULTS["layers_hidden"])
            )
            if audio.get("model_type", "whisper") != "whisper":
                raise ValueError("MiniCPM-o requires a Whisper acoustic encoder")
            for name in ("d_model", "encoder_ffn_dim", "encoder_attention_heads", "layers_hidden",
                         "max_source_positions", "mel_bins"):
                _positive_int(audio[name], f"audio {name}")
            chunk = config.get("audio_chunk_length", 1.0)
            if type(chunk) not in (float, int) or not math.isfinite(chunk) or 0 < chunk < 0.02:
                raise ValueError("MiniCPM-o audio_chunk_length must describe at least one encoded frame or full attention")
            self.audio_chunk_frames = max(0, int(chunk * 50))
            pool = config.get("audio_pool_step")
            if pool is None:
                pool = 2 if self.version == 2.6 else 5
            self.audio_pool_step = _positive_int(pool, "audio_pool_step")
            self.apm = _AcousticEncoder(audio)
            width = audio["encoder_ffn_dim"] // 4 if self.version == 2.6 else audio["d_model"]
            if width != audio["d_model"]:
                raise ValueError("MiniCPM-o 2.6 audio projection width must match its acoustic encoder")
            self.audio_projection_layer = _AudioProjector(width, config["hidden_size"])
        self.eval()

    def _build_vision(self, config, text_width):
        if config.get("init_vision", True):
            super()._build_vision(config, text_width)

    def _audio_rows(self, input_ids, features, lengths, bounds):
        if self.apm is None:
            raise ValueError("The MiniCPM-o checkpoint requires init_audio for audio inputs")
        if not torch.is_tensor(features) or features.ndim != 3 or features.size(1) != self.apm.conv1.in_channels:
            raise ValueError("audio_features must have shape [recordings, mel_bins, frames]")
        if lengths is None or bounds is None or not len(lengths) == len(bounds) == input_ids.size(0):
            raise ValueError("Provide one audio_feature_lens and audio_bounds row per prompt")
        by_prompt = [torch.as_tensor(row, device=features.device) for row in lengths]
        if any(row.ndim != 1 or (row.numel() and row.dtype not in (torch.int32, torch.int64)) for row in by_prompt):
            raise ValueError("audio_feature_lens rows must contain integer frame counts")
        lengths = torch.cat([row.long() for row in by_prompt])
        if (lengths.numel() != features.size(0) or (lengths <= 0).any() or (lengths > features.size(2)).any()
                or (features.size(2) + 1) // 2 > self.apm.embed_positions.num_embeddings):
            raise ValueError("Each recording needs a valid frame count within the acoustic position table")
        hidden = self.apm(features, lengths.to(self.apm.conv1.weight.device), self.audio_chunk_frames)
        projected = self.audio_projection_layer(hidden)
        pool = self.audio_pool_step
        pooled = F.avg_pool1d(projected.transpose(1, 2), pool).transpose(1, 2) if hidden.size(1) >= pool else projected[:, :0]
        sizes = ((lengths + 1) // 2 // pool).tolist()
        encoded = [record[:size] for record, size in zip(pooled, sizes, strict=True)]
        rows, offset = [], 0
        for prompt_lengths in by_prompt:
            stop = offset + len(prompt_lengths)
            rows.append(torch.cat(encoded[offset:stop]) if stop > offset else pooled.new_empty(0, pooled.size(2)))
            offset = stop
        return rows

    def media_embeddings(self, input_ids, pixel_values, *, tgt_sizes=None, image_bound=None, image_sizes=None,
                         audio_features=None, audio_feature_lens=None, audio_bounds=None, spk_bounds=None):
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        embeds = None
        if _present(pixel_values):
            if self.vpm is None:
                raise ValueError("The MiniCPM-o checkpoint requires init_vision for visual inputs")
            embeds = super().media_embeddings(input_ids, pixel_values, tgt_sizes=tgt_sizes, image_bound=image_bound)
        elif _present(image_bound) or _present(tgt_sizes):
            raise ValueError("MiniCPM-o image bounds and grids require pixel_values")
        if audio_features is None or len(audio_features) == 0:
            if _present(audio_bounds) or _present(audio_feature_lens):
                raise ValueError("MiniCPM-o audio bounds and lengths require audio_features")
            return embeds
        audio = self._audio_rows(input_ids, audio_features, audio_feature_lens, audio_bounds)
        if embeds is None:
            embeds = self.llm.embed(input_ids)
        for row, (frame, bounds) in enumerate(zip(audio, audio_bounds, strict=True)):
            indices = prompt_media_indices(bounds, input_ids.size(1), "Audio")
            if len(indices) != frame.size(0):
                raise ValueError("Audio bounds must select one text position per pooled audio feature")
            if image_bound is not None and _present(pixel_values):
                visual = prompt_media_indices(image_bound[row], input_ids.size(1), "Image")
                if set(visual).intersection(indices):
                    raise ValueError("Image and audio bounds must select distinct positions")
            embeds[row, indices] = frame.to(embeds)
        return embeds
