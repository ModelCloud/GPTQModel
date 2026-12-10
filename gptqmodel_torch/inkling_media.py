# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Prepared-pixel and discrete audio conditioning for the original Inkling."""

import torch
from torch import nn

from .inkling import StandaloneInklingText
from .inkling_checkpoint import inkling_checkpoint_config, normalize_inkling_index
from .inkling_ops import inkling_image_features, inkling_image_layers
from .inkling_vocabulary import with_output_rows
from .llama import _positive_int, _RMSNorm
from .llava import _ImageTokenDecoder


class InklingVisionEncoder(nn.Module):
    def __init__(self, width, channels, time, patch, depth, eps):
        super().__init__()
        self.input_channels, self.temporal_patch_size, self.patch_size = channels, time, patch
        self.encoder_layers = inkling_image_layers(width, channels, time, patch, depth)
        self.final_norm = _RMSNorm(width, eps)

    def forward(self, pixels):
        if pixels.ndim != 5 or pixels.size(-1) != self.input_channels or any(
            size <= 0 or size % patch for size, patch in zip(
                pixels.shape[1:4], (self.temporal_patch_size, self.patch_size, self.patch_size), strict=True,
            )
        ):
            raise ValueError("Inkling pixels must contain whole temporal and spatial patches in [tiles, time, height, width, channels]")
        return inkling_image_features(self.encoder_layers, self.final_norm, pixels)


class _AudioEncoder(nn.Module):
    def __init__(self, config, width):
        super().__init__()
        self.bins = _positive_int(config.get("n_mel_bins", 80), "n_mel_bins")
        self.codebook = _positive_int(config.get("mel_vocab_size", 256), "mel_vocab_size")
        self.token_embedding = nn.Embedding(self.bins * self.codebook, width)
        self.norm = _RMSNorm(width, config.get("rms_norm_eps", 1e-6))

    def forward(self, ids):
        if ids.ndim != 2 or ids.size(1) != self.bins or ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Inkling audio input must contain one integer code per mel bin")
        if ids.numel() and (ids.min() < 0 or ids.max() >= self.codebook):
            raise ValueError("Inkling audio code is outside its mel vocabulary")
        offsets = self.codebook * torch.arange(self.bins, device=ids.device)
        return self.norm(self.token_embedding(ids + offsets).sum(-2))


class StandaloneInklingMedia(_ImageTokenDecoder):
    family = "inkling_mm_model"
    vision_options = frozenset({"audio_input_ids", "audio_input_ids_mask"})
    auxiliary_tensor_prefixes = StandaloneInklingText.auxiliary_tensor_prefixes

    def __init__(self, config, *, head_width=None):
        super().__init__()
        config = with_output_rows(config, head_width)
        if config.get("model_type") != self.family or config.get("architectures") not in (None, [], ["InklingForConditionalGeneration"]):
            raise ValueError("Expected InklingForConditionalGeneration")
        self.config = config.copy()
        text = dict(config["text_config"])
        if text.get("model_type", "inkling_text") != "inkling_text":
            raise ValueError("Expected an original Inkling text backbone")
        text.update(model_type="inkling_text", quantization_config=config.get("quantization_config"))
        text.pop("architectures", None)
        self.tied_weights = text.get("tie_word_embeddings", config.get("tie_word_embeddings", False))
        text["tie_word_embeddings"] = self.tied_weights
        if self.tied_weights:
            vocabulary = text["vocabulary"]
            text["vocabulary"] = vocabulary.with_default_output_rows(vocabulary.embedding_rows)
        self.image_token_id = config.get("image_token_id", 200054)
        self.audio_token_id = config.get("audio_token_id", 200053)
        media_ids = (self.image_token_id, self.audio_token_id)
        if len(set(media_ids)) != 2 or any(type(token) is not int or not 0 <= token < text["vocabulary"].embedding_rows for token in media_ids):
            raise ValueError("Inkling requires distinct image and audio placeholders within the token vocabulary")
        self.model = nn.Module()
        width = text.get("hidden_size", 6144)
        vision = config.get("vision_config") or {}
        if vision.get("vision_encoder_type", "hmlp") != "hmlp":
            raise ValueError("Standalone Inkling requires the published hierarchical image encoder")
        channels, time, patch, depth = (_positive_int(value, name) for name, value in (
            ("channels", vision.get("channels", vision.get("n_channels", 3))),
            ("temporal_patch_size", vision.get("temporal_patch_size", 2)),
            ("patch_size", vision.get("patch_size", 40)),
            ("layers_hidden", vision.get("layers_hidden", 4)),
        ))
        self.model.vision_tower = InklingVisionEncoder(width, channels, time, patch, depth, vision.get("rms_norm_eps", 1e-6))
        self.model.audio_tower = _AudioEncoder(config.get("audio_config") or {}, width)
        decoder = self._attach_decoder(text, StandaloneInklingText)
        self.text_config = decoder.config
        self.keep_in_fp32 = {
            key.replace("model.", "model.language_model.", 1) if key.startswith("model.") else key
            for key in decoder.keep_in_fp32
        }

    @classmethod
    def from_dense_index(cls, config, index):
        return cls(inkling_checkpoint_config(config, index))

    from_packed_index = from_dense_index

    def normalize_checkpoint_index(self, index):
        return normalize_inkling_index(index, self.text_config, backbone="model.language_model")

    def get_image_features(self, pixels):
        return self.model.vision_tower(pixels).flatten(0, 3)

    def media_embeddings(self, input_ids, pixel_values, *, audio_input_ids=None, audio_input_ids_mask=None):
        if audio_input_ids_mask is not None and audio_input_ids is None:
            raise ValueError("An Inkling audio mask requires audio input IDs")
        if pixel_values is None and audio_input_ids is None:
            return None
        hidden = self.get_input_embeddings()(input_ids)
        if pixel_values is not None:
            images = self.get_image_features(pixel_values)
            hidden = self.merge_features(hidden, input_ids == self.image_token_id, images)
        if audio_input_ids is not None:
            if audio_input_ids.ndim != 3 or audio_input_ids.size(0) != input_ids.size(0):
                raise ValueError("Inkling audio inputs must have shape [batch, frames, mel bins]")
            if audio_input_ids_mask is None:
                frames = audio_input_ids.flatten(0, 1)
            else:
                if audio_input_ids_mask.shape != audio_input_ids.shape[:2]:
                    raise ValueError("Inkling audio mask must match the frame dimensions")
                frames = audio_input_ids[audio_input_ids_mask.bool()]
            audio = self.model.audio_tower(frames)
            hidden = self.merge_features(hidden, input_ids == self.audio_token_id, audio, modality="audio")
        return hidden
