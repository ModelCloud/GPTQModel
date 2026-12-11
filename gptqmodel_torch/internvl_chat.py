# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone inference for legacy OpenGVLab InternVL chat checkpoints."""

import math

import torch
from torch import nn

from .checkpoint import rename_checkpoint_keys, rename_checkpoint_prefixes
from .internvl import (
    _internvl_merge_size,
    _internvl_vision_config,
    _InternVLAttention,
    _patch_tokens,
    _select_vision_patches,
    _vision_layer_norm,
    _vision_residual,
)
from .llama import decoder_class
from .llava import _ImageTokenDecoder, _VisionMLP
from .phi3 import _Phi3Backbone, fused_gate_up_layers
from .vision_patches import merge_square_patches


def _normalize_chat_checkpoint_index(index):
    # The legacy chat runtime nests the text decoder under ``language_model``
    # while current releases publish it under ``model.language_model``.
    aliases = (
        ("language_model.", "language_model."),
        ("lm_head.", "language_model.lm_head."),
        ("model.language_model.", "language_model.model."),
    )
    index = rename_checkpoint_prefixes(index, aliases, "internvl_chat")

    def vision_mlp(name):
        # Canonical vision towers spell the patch-merger MLP ``up``/``down``;
        # this runtime keeps the released ``fc1``/``fc2`` names.
        if ".vision_tower." in name or "vision_model." in name:
            return name.replace(".mlp.up.", ".mlp.fc1.").replace(".mlp.down.", ".mlp.fc2.")
        return name

    return rename_checkpoint_keys(index, vision_mlp, "internvl_chat")


class _ChatPatchEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        patches = config["patch_size"]
        width = config["hidden_size"]
        self.grid = tuple(size // patch for size, patch in zip(config["image_size"], patches, strict=True))
        self.class_embedding = nn.Parameter(torch.empty(1, 1, width))
        self.position_embedding = nn.Parameter(torch.empty(1, math.prod(self.grid) + 1, width))
        self.patch_embedding = nn.Conv2d(config["channels"], width, patches, stride=patches)

    def forward(self, pixels):
        return _patch_tokens(pixels, self.patch_embedding, self.class_embedding, self.position_embedding, self.grid)


class _ChatVisionAttention(_InternVLAttention):
    output_projection_name = "proj"


class _ChatVisionLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = _ChatVisionAttention(config, fused_qkv=True)
        self.mlp = _VisionMLP(config)
        self.input_layernorm = _vision_layer_norm(config)
        self.post_attention_layernorm = _vision_layer_norm(config)
        self.ls1 = nn.Parameter(torch.empty(config["hidden_size"]))
        self.ls2 = nn.Parameter(torch.empty(config["hidden_size"]))

    def forward(self, x):
        x = _vision_residual(x, self.ls1, self.input_layernorm, self.self_attn)
        return _vision_residual(x, self.ls2, self.post_attention_layernorm, self.mlp)


class _ChatVision(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = _ChatPatchEmbeddings(config)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(_ChatVisionLayer(config) for _ in range(config["layers_hidden"]))

    def forward(self, pixels, index):
        return _select_vision_patches(self.embeddings, self.encoder.layers, pixels, index)


_TEXT_ARCHITECTURES = {
    "internlm2": "InternLM2ForCausalLM",
    "llama": "LlamaForCausalLM",
    "phi3": "Phi3ForCausalLM",
    "qwen2": "Qwen2ForCausalLM",
    "qwen3": "Qwen3ForCausalLM",
    "qwen3_moe": "Qwen3MoeForCausalLM",
}


class StandaloneInternVLChat(_ImageTokenDecoder):
    """InternVL with fused vision projections and its original language-model hierarchy."""

    vision_options = frozenset({"image_flags", "img_context_token_id", "visual_features"})
    normalize_checkpoint_index = staticmethod(_normalize_chat_checkpoint_index)

    def __init__(self, config, *, phi3_fused_layers=None):
        super().__init__()
        if config.get("model_type") != "internvl_chat" or config.get("architectures") not in (
            None, [], ["InternVLChatModel"],
        ):
            raise ValueError("Expected an InternVLChatModel checkpoint")
        if config.get("use_backbone_lora") or config.get("use_llm_lora"):
            raise ValueError("Merge InternVL LoRA adapters into the base checkpoint before loading")
        self.config = config.copy()
        text = dict(config.get("llm_config") or {})
        architecture = _TEXT_ARCHITECTURES.get(text.get("model_type"))
        if architecture is None or text.get("architectures") not in (None, [], [architecture]):
            raise ValueError("Unsupported InternVL chat text decoder")
        self.tied_weights = text.get("tie_word_embeddings", config.get("tie_word_embeddings", False))
        text.update(tie_word_embeddings=self.tied_weights, quantization_config=config.get("quantization_config"))

        vision = dict(config.get("vision_config") or {})
        if vision.get("model_type", "intern_vit_6b") != "intern_vit_6b":
            raise ValueError("Expected an InternViT tower in the InternVL chat checkpoint")
        vision.update(attention_bias=vision.get("qkv_bias", True), use_qk_norm=vision.get("qk_normalization", False))
        vision = _internvl_vision_config(vision)
        self.spatial_merge, _ = _internvl_merge_size(
            vision, config.get("downsample_ratio", 0.5), config.get("force_image_size"),
        )
        self.select_layer = config.get("select_layer", -1)
        self.ps_version = config.get("ps_version", "v2")
        if self.ps_version not in ("v1", "v2"):
            raise ValueError("InternVL ps_version must be v1 or v2")
        self.image_token_id = config.get("img_context_token_id")
        if self.image_token_id is not None:
            self._validate_image_token(self.image_token_id, text["vocab"])

        if text["model_type"] == "phi3":
            layers = range(text["layers_hidden"]) if phi3_fused_layers is None else phi3_fused_layers
            self.language_model = _Phi3Backbone(text, fused_layers=layers)
        else:
            self.language_model = decoder_class(text)(text)
        # The text backbone may register canonical attention slots; accept the
        # checkpoint spelling its family publishes.
        self.checkpoint_attention_aliases = getattr(self.language_model, "checkpoint_attention_aliases", None)
        self.tied_embedding_key = "language_model." + getattr(
            self.language_model, "tied_embedding_key", "model.token_embedding.weight",
        )
        self.tied_head_key = "language_model." + getattr(self.language_model, "tied_head_key", "lm_head.weight")
        self._text_forward = self.language_model.forward
        self._text_dispatch = self.language_model.continuous_dispatch
        self.vision_model = _ChatVision(vision)
        width = vision["hidden_size"] * self.spatial_merge**2
        text_width = text["hidden_size"]
        self.mlp1 = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, text_width), nn.GELU(), nn.Linear(text_width, text_width),
        )
        self.eval()

    @classmethod
    def from_packed_index(cls, config, index):
        text = config.get("llm_config") or {}
        fused = fused_gate_up_layers(text, index, "language_model.model.layers") if text.get("model_type") == "phi3" else None
        return cls(config, phi3_fused_layers=fused)

    def get_input_embeddings(self):
        return self.language_model.token_embedding

    def get_image_features(self, pixel_values):
        patches = self.vision_model(pixel_values, self.select_layer)
        features = merge_square_patches(patches, self.spatial_merge)
        if self.ps_version == "v1":
            side = math.isqrt(features.size(1))
            features = features.unflatten(1, (side, side)).transpose(1, 2).flatten(1, 2)
        return self.mlp1(features)

    @staticmethod
    def _validate_image_token(token_id, vocabulary_size):
        if type(token_id) is not int or not 0 <= token_id < vocabulary_size:
            raise ValueError("img_context_token_id must identify a token in the text vocabulary")

    def media_embeddings(self, input_ids, pixel_values, *, image_flags=None, img_context_token_id=None,
                         visual_features=None):
        if pixel_values is None and visual_features is None:
            return None
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        embeddings = self.get_input_embeddings()
        token_id = self.image_token_id if img_context_token_id is None else img_context_token_id
        self._validate_image_token(token_id, embeddings.num_embeddings)
        features = self.get_image_features(pixel_values) if visual_features is None else visual_features
        if features.ndim not in (2, 3):
            raise ValueError("visual_features must contain flat text embeddings or projected tiles")
        if image_flags is not None:
            flags = torch.as_tensor(image_flags, device=features.device).reshape(-1)
            if flags.numel() != features.size(0):
                raise ValueError("image_flags must contain one entry per image tile")
            features = features[flags == 1]
        return self.merge_features(embeddings(input_ids), input_ids == token_id, features)
