# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-VL with a SigLIP patch encoder and packed Llama decoder."""

import math

import torch
from torch import nn

from .llava import _ImageTokenDecoder, _pair, _VisionLayer, _VisionMLP
from .vision_patches import patch_position_ids


class _SiglipEncoder(nn.Module):
    def __init__(self, config, *, embeddings=None):
        super().__init__()
        width = config["hidden_size"]
        if embeddings is None:
            self.size = _pair(config["image_size"])
            patch = _pair(config["patch_size"])
            self.embeddings = nn.Module()
            self.embeddings.patch_embedding = nn.Conv2d(config["num_channels"], width, patch, stride=patch)
            count = (self.size[0] // patch[0]) * (self.size[1] // patch[1])
            self.embeddings.position_embedding = nn.Embedding(count, width)
        else:
            self.embeddings = embeddings
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(_VisionLayer(config) for _ in range(config["num_hidden_layers"]))
        self.post_layernorm = nn.LayerNorm(width, eps=config["layer_norm_eps"])
        # DeepSeek-VL projects all normalized patches. The optional SigLIP
        # contrastive pooling head still belongs to the dense checkpoint.
        if config["vision_use_head"]:
            self.head = nn.Module()
            self.head.probe = nn.Parameter(torch.empty(1, 1, width))
            self.head.attention = nn.MultiheadAttention(width, config["num_attention_heads"], batch_first=True)
            self.head.layernorm = nn.LayerNorm(width, eps=config["layer_norm_eps"])
            self.head.mlp = _VisionMLP(config)

    def forward(self, pixels, *, feature_indices=None, feature_layer=None):
        patch = self.embeddings.patch_embedding
        if pixels.ndim != 4 or pixels.size(1) != patch.in_channels or tuple(pixels.shape[-2:]) != self.size:
            raise ValueError(
                f"SigLIP expects [images, {patch.in_channels}, {self.size[0]}, {self.size[1]}] pixels"
            )
        tokens = patch(pixels.to(dtype=patch.weight.dtype)).flatten(2).transpose(1, 2)
        tokens = tokens + self.embeddings.position_embedding.weight
        return self.encode_tokens(tokens, feature_indices=feature_indices, feature_layer=feature_layer)

    def encode_tokens(self, tokens, attention_mask=None, *, feature_layer=None, feature_indices=None):
        layers = self.encoder.layers
        if feature_layer is not None:
            depth = range(len(layers) + 1)[feature_layer]
            layers = layers[:depth]
        intermediate = []
        for index, layer in enumerate(layers):
            tokens = layer(tokens, attention_mask)
            if feature_indices is not None and index in feature_indices:
                intermediate.append(tokens)
        output = self.post_layernorm(tokens) if feature_layer is None else tokens
        return output if feature_indices is None else (output, intermediate)


class _MaskedSiglipEncoder(_SiglipEncoder):
    def forward(self, pixels, patch_mask=None, *, feature_layer=None):
        proj = self.embeddings.patch_embedding
        grid = proj(pixels.to(dtype=proj.weight.dtype))
        if patch_mask is None:
            patch_mask = torch.ones_like(grid[:, 0], dtype=torch.bool)
        tokens = grid.flatten(2).transpose(1, 2)
        side = math.isqrt(self.embeddings.position_embedding.num_embeddings)
        tokens = tokens + self.embeddings.position_embedding(patch_position_ids(patch_mask, side))
        return self.encode_tokens(tokens, patch_mask.flatten(1)[:, None, None, :], feature_layer=feature_layer)


class StandaloneDeepseekVL(_ImageTokenDecoder):
    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "deepseek_vl" or config.get("architectures") not in (
            None,
            [],
            ["DeepseekVLForConditionalGeneration"],
        ):
            raise ValueError("Expected DeepseekVLForConditionalGeneration")
        vision = {
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "image_size": 224,
            "patch_size": 16,
            "num_channels": 3,
            "hidden_act": "gelu_pytorch_tanh",
            "layer_norm_eps": 1e-6,
            "vision_use_head": True,
        }
        vision.update(config.get("vision_config") or {})
        text = {
            "model_type": "llama",
            "vocab_size": 32000,
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
        }
        text.update(config.get("text_config") or {})
        if text["model_type"] != "llama" or vision.get("model_type", "siglip_vision_model") != "siglip_vision_model":
            raise ValueError("DeepSeek-VL requires SigLIP vision and Llama text")
        self.config = config.copy()
        self.tied_weights = bool(config.get("tie_word_embeddings", True))
        text["tie_word_embeddings"] = self.tied_weights
        text["quantization_config"] = config.get("quantization_config")
        self.image_token_id = config.get("image_token_id", 100015)
        self.model = nn.Module()
        self.model.vision_model = _SiglipEncoder(vision)
        self.model.aligner = nn.Module()
        self.model.aligner.linear1 = nn.Linear(vision["hidden_size"], text["hidden_size"])
        self.model.aligner.linear2 = nn.Linear(text["hidden_size"], text["hidden_size"])
        self._attach_decoder(text)

    def get_image_features(self, pixel_values):
        patches = self.model.vision_model(pixel_values)
        aligner = self.model.aligner
        return aligner.linear2(torch.nn.functional.gelu(aligner.linear1(patches)))
