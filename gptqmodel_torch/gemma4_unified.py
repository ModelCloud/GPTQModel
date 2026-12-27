# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 Unified generation from processor patches and waveform frames."""

import torch
from torch import nn

from .checkpoint import rename_checkpoint_prefixes
from .gemma3_vision import vision_block_masks
from .gemma4 import StandaloneGemma4UnifiedText, _Norm
from .llava import _ImageTokenDecoder, _ModalPrefill


class _Projection(nn.Module):
    def __init__(self, width, text_width, eps):
        super().__init__()
        self.embedding_pre_projection_norm = _Norm(width, eps, False)
        self.embedding_projection = nn.Linear(width, text_width, bias=False)

    def forward(self, x):
        x = x.to(dtype=self.embedding_projection.weight.dtype)
        return self.embedding_projection(self.embedding_pre_projection_norm(x))


class _Vision(nn.Module):
    def __init__(self, cfg, text_width):
        super().__init__()
        width = cfg["patch_embedding"].embedding_dim
        patch = 3 * (cfg.get("patch_size", 16) * cfg.get("pooling_kernel_size", 3)) ** 2
        self.patch_ln1 = nn.LayerNorm(patch)
        self.patch_dense = nn.Linear(patch, width)
        self.patch_ln2 = nn.LayerNorm(width)
        self.pos_embedding = nn.Parameter(torch.empty(cfg["patch_embedding"].positions, 2, width))
        self.pos_norm = nn.LayerNorm(width)
        self.multimodal_embedder = _Projection(width, text_width, cfg.get("rms_norm_eps", 1e-6))

    def forward(self, pixels, coordinates):
        if coordinates is None or pixels.ndim != 3 or coordinates.shape != (*pixels.shape[:2], 2):
            raise ValueError("Vision patches require matching two-axis position IDs")
        pixels = pixels.to(dtype=self.patch_dense.weight.dtype)
        x = self.patch_ln2(self.patch_dense(self.patch_ln1(pixels)))
        axes = torch.arange(2, device=coordinates.device)
        pos = self.pos_embedding[coordinates.clamp_min(0), axes]
        pos = (pos * (coordinates != -1).unsqueeze(-1)).sum(-2)
        projected = self.multimodal_embedder(self.pos_norm(x + pos))
        return projected[(coordinates != -1).all(-1)]


class _Prefill(_ModalPrefill):
    def valid_prompt_token(self, token, vocab_size):
        return token in self.model.media_ids or 0 <= token < vocab_size


class StandaloneGemma4Unified(_ImageTokenDecoder):
    family = "gemma4_unified"
    architecture = "Gemma4UnifiedForConditionalGeneration"
    decoder_class = StandaloneGemma4UnifiedText
    local_vision_only = False
    default_window = 1024
    default_bidirectional = "vision"

    processor_options = frozenset(
        {
            "pixel_values",
            "image_position_ids",
            "pixel_values_videos",
            "video_position_ids",
            "num_frames_per_video",
            "input_features",
            "input_features_mask",
            "mm_token_type_ids",
        }
    )

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None,
            [],
            [self.architecture],
        ):
            raise ValueError(f"Expected {self.architecture}")
        self.config = config.copy()
        text = {"model_type": self.family + "_text", **(config.get("text_config") or {})}
        width = text.get("hidden_size", 2304)
        self.window = text.get("sliding_window", self.default_window)
        self.bidirectional = text.get("use_bidirectional_attention", self.default_bidirectional) == "vision"
        self.tied_weights = bool(config.get("tie_word_embeddings", True))
        self.text_pad_token_id = text.get("pad_token_id") or 0
        text["tie_word_embeddings"] = self.tied_weights
        text["quantization_config"] = config.get("quantization_config")
        self.media_ids = (
            config.get("image_token_id", 258880),
            config.get("video_token_id", 258884),
            config.get("audio_token_id", 258881),
        )
        self.model = nn.Module()
        # Media towers are optional per checkpoint; the composite decoder
        # registers them when the matching config section is present.
        self.model.vision_tower = None
        self.model.audio_tower = None
        self._build_media(config, width)
        self._attach_decoder(text, self.decoder_class)

    def _build_media(self, config, width):
        vision = config.get("vision_config")
        if vision is not None:
            self.model.embed_vision = _Vision(vision, width)
        audio = config.get("audio_config")
        if audio is not None:
            self.model.embed_audio = _Projection(
                audio.get("audio_embed_dim", 640), width, audio.get("rms_norm_eps", 1e-6)
            )

    @staticmethod
    def normalize_checkpoint_index(index):
        return rename_checkpoint_prefixes(index, (
            ("model.vision_embedder.", "model.embed_vision."),
            ("model.embed_vision.embedding_projection.", "model.embed_vision.multimodal_embedder.embedding_projection."),
        ), "Gemma 4 Unified")

    def get_image_features(self, pixel_values, image_position_ids):
        return self.model.embed_vision(pixel_values, image_position_ids)

    def get_video_features(self, pixel_values_videos, video_position_ids):
        pixels = pixel_values_videos.reshape(-1, *pixel_values_videos.shape[-2:])
        return self.get_image_features(pixels, video_position_ids.reshape(*pixels.shape[:2], 2))

    def get_audio_features(self, input_features, input_features_mask=None):
        features = self.model.embed_audio(input_features)
        return features.flatten(0, 1) if input_features_mask is None else features[input_features_mask.bool()]

    def forward(
        self,
        input_ids,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        pixel_values=None,
        image_position_ids=None,
        pixel_values_videos=None,
        video_position_ids=None,
        num_frames_per_video=None,
        input_features=None,
        input_features_mask=None,
        mm_token_type_ids=None,
    ):
        ids, masks = self._text_tokens(input_ids)
        x = self.get_input_embeddings()(ids)
        media = (
            self.get_image_features(pixel_values, image_position_ids) if pixel_values is not None else None,
            self.get_video_features(pixel_values_videos, video_position_ids)
            if pixel_values_videos is not None
            else None,
            self.get_audio_features(input_features, input_features_mask) if input_features is not None else None,
        )
        for mask, features in zip(masks, media):
            if features is not None:
                if int(mask.sum()) != features.size(0):
                    raise ValueError("Gemma 4 modality features must match the placeholder count")
                x = x.masked_scatter(mask.unsqueeze(-1), features.to(x))
        if self.bidirectional and mm_token_type_ids is not None and not isinstance(attention_mask, dict):
            vision = (mm_token_type_ids == 1) | (mm_token_type_ids == 2)
            attention_mask = vision_block_masks(vision, attention_mask, input_ids.size(1), cache, self.window, local_vision_only=self.local_vision_only)
        return self._text_forward(
            inputs_embeds=x, position_ids=position_ids, attention_mask=attention_mask, cache=cache, use_cache=use_cache,
            **self._token_inputs(ids),
        )

    def _text_tokens(self, input_ids):
        image, video, audio = (input_ids == token for token in self.media_ids)
        ids = input_ids.masked_fill(image | video | audio, self.text_pad_token_id)
        return ids, (image, video, audio)

    def _token_inputs(self, ids):
        return {}

    def continuous_dispatch(self, **kwargs):
        dispatcher = super().continuous_dispatch(**kwargs)
        text_forward = dispatcher.forward

        def forward_text(*, input_ids, **inputs):
            ids, _ = self._text_tokens(input_ids)
            return text_forward(input_ids=ids, **inputs)

        dispatcher.forward = forward_text
        dispatcher.conditional = _Prefill(self)
        return dispatcher
