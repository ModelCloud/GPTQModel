# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Gemma 4 generation with processor-produced vision patches and mel spectrograms."""

from types import SimpleNamespace

import torch
from torch import nn

from .gemma4 import StandaloneGemma4Text
from .gemma4_media import AudioTowerLayers, Gemma4ClippableLinear, VisionTowerLayers
from .gemma4_unified import StandaloneGemma4Unified, _Projection


class _VisionTower(VisionTowerLayers, nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = SimpleNamespace(
            **{
                "hidden_size": 768,
                "intermediate_size": 3072,
                "layers_hidden": 16,
                "attention_heads": 12,
                "key_value_heads": 12,
                "head_dim": 64,
                "hidden_activation": "gelu_pytorch_tanh",
                "rms_norm_eps": 1e-6,
                "attention_dropout": 0.0,
                "pooling_kernel_size": 3,
                "patch_size": 16,
                "position_embedding_size": 10240,
                "use_clipped_linears": False,
                "standardize": False,
                **cfg,
            }
        )
        rope = self.config.rope_parameters = {
            "rope_type": "axial",
            "rope_theta": 100.0,
            **(cfg.get("rope_parameters") or {}),
        }
        # Earlier Gemma 4 assets used "default" for the same two-axis rotary calculation.
        if rope["rope_type"] == "default":
            rope["rope_type"] = "axial"
        if rope["rope_type"] != "axial" or self.config.head_dim % 4:
            raise ValueError("Gemma 4 vision requires axial rotary embeddings with head_dim divisible by four")
        self.build_vision(self.config)

    def initialize_runtime_buffers(self, device):
        rotary = self.encoder.rotary_emb
        rotary.inv_freq = rotary.frequencies(device)
        rotary.original_inv_freq = rotary.inv_freq.clone()

    def features(self, pixel_values, image_position_ids):
        if (
            image_position_ids is None or pixel_values.ndim != 3
            or image_position_ids.shape != (*pixel_values.shape[:2], 2)
            or pixel_values.shape[-1] != self.patch_embedder.input_proj.in_features
        ):
            raise ValueError("Gemma 4 media requires matching image patches and two-axis positions")
        return self.encode_vision(pixel_values.to(self.patch_embedder.input_proj.weight.dtype), image_position_ids)


class _AudioTower(AudioTowerLayers, nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = SimpleNamespace(
            **{
                "hidden_size": 1024,
                "layers_hidden": 12,
                "attention_heads": 8,
                "hidden_act": "silu",
                "subsampling_conv_channels": (128, 32),
                "conv_kernel_size": 5,
                "residual_weight": 0.5,
                "attention_chunk_size": 12,
                "attention_context_left": 13,
                "attention_context_right": 0,
                "attention_logit_cap": 50.0,
                "attention_invalid_logits_value": -1e9,
                "use_clipped_linears": True,
                "rms_norm_eps": 1e-6,
                "gradient_clipping": 1e10,
                "output_proj_dims": 1536,
                **cfg,
            }
        )
        self.build_audio(self.config)


class StandaloneGemma4(StandaloneGemma4Unified):
    family = "gemma4"
    architecture = "Gemma4ForConditionalGeneration"
    decoder_class = StandaloneGemma4Text
    local_vision_only = True
    default_window = 512
    default_bidirectional = None

    def allows_nonfinite_dense(self, name, value):
        owner, _, field = name.rpartition(".")
        if value.numel() != 1 or not isinstance(self.get_submodule(owner), Gemma4ClippableLinear):
            return False
        if field in ("input_min", "output_min"):
            return torch.isneginf(value).item()
        return field in ("input_max", "output_max") and torch.isposinf(value).item()

    def normalize_checkpoint_index(self, index):
        return self.calibration_decoder.normalize_checkpoint_index(index, layers="model.language_model.layers")

    def _build_media(self, config, width):
        for name, tower_class in (("vision", _VisionTower), ("audio", _AudioTower)):
            cfg = config.get(name + "_config")
            if cfg is None:
                continue
            if cfg.get("model_type", "gemma4_" + name) != "gemma4_" + name:
                raise ValueError(f"Expected a Gemma 4 {name} configuration")
            tower = tower_class(cfg)
            setattr(self.model, name + "_tower", tower)
            dim = tower.config.hidden_size if name == "vision" else tower.config.output_proj_dims
            setattr(self.model, "embed_" + name, _Projection(dim, width, tower.config.rms_norm_eps))

    def _attach_decoder(self, text, decoder_class):
        decoder = super()._attach_decoder(text, decoder_class)
        self._lookup_tokens = decoder.lookup_per_layer_inputs if decoder.ple_width else None

    def _token_inputs(self, ids):
        return {"per_layer_inputs": self._lookup_tokens(ids)} if self._lookup_tokens is not None else {}

    def initialize_runtime_buffers(self, device):
        if hasattr(self.model, "vision_tower"):
            self.model.vision_tower.initialize_runtime_buffers(device)
        if hasattr(self.model, "audio_tower"):
            pos = self.model.audio_tower.rel_pos_enc
            pos.inv_timescales = pos.timescales(device)

    def get_image_features(self, pixel_values, image_position_ids):
        tower = getattr(self.model, "vision_tower", None)
        if tower is None:
            raise ValueError("Image and video require a configured Gemma 4 vision tower")
        return self.model.embed_vision(tower.features(pixel_values, image_position_ids))

    def get_audio_features(self, input_features, input_features_mask=None):
        tower = getattr(self.model, "audio_tower", None)
        if (
            tower is None
            or input_features.ndim != 3
            or input_features.size(-1) != tower.config.subsampling_conv_channels[0]
        ):
            raise ValueError("Audio requires a batched mel spectrogram matching the configured Gemma 4 audio tower")
        if input_features_mask is not None and input_features_mask.shape != input_features.shape[:2]:
            raise ValueError("Gemma 4 audio feature masks must cover the spectrogram time axis")
        features, mask = tower.encode_audio(input_features.to(tower.output_proj.weight.dtype), input_features_mask)
        features = self.model.embed_audio(features)
        return features.flatten(0, 1) if mask is None else features[mask.bool()]
