# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Mistral Small 3.1 with a Pixtral image tower and spatial patch merging."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import rename_checkpoint_keys
from .llama import StandaloneMistral
from .llama_layers import LlamaRMSNorm
from .llava import _ImageTokenDecoder, _normalize_image_checkpoint_prefixes
from .nn import apply_rotary
from .pixtral_layers import Mistral3MultiModalProjector, PixtralMLP, PixtralVisionRotaryEmbedding


class _PixtralBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.head_dim = config.head_dim
        self.input_layernorm = LlamaRMSNorm(width, 1e-5)
        self.ffn_norm = LlamaRMSNorm(width, 1e-5)
        self.self_attn = nn.ModuleDict(
            {name: nn.Linear(width, width, bias=False) for name in ("q", "k", "v", "out")}
        )
        self.mlp = PixtralMLP(config)

    def forward(self, x, rotation):
        norm = self.input_layernorm(x)
        cos, sin = rotation

        def project(name):
            value = self.self_attn[name](norm).view(1, x.size(1), -1, self.head_dim).transpose(1, 2)
            if name == "v":
                return value
            return apply_rotary(value, cos, sin)

        output = F.scaled_dot_product_attention(project("q"), project("k"), project("v"))
        x = x + self.self_attn.out(output.transpose(1, 2).reshape_as(x))
        return x + self.mlp(self.ffn_norm(x))


class _PixtralVision(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_conv = nn.Conv2d(
            config.channels, config.hidden_size, config.patch_size, stride=config.patch_size, bias=False
        )
        self.ln_pre = LlamaRMSNorm(config.hidden_size, 1e-5)
        self.rotary_emb = PixtralVisionRotaryEmbedding(config)
        self.transformer = nn.Module()
        self.transformer.layers = nn.ModuleList(_PixtralBlock(config) for _ in range(config.layers_hidden))

    def initialize_runtime_buffers(self, device):
        with torch.device(device):
            self.rotary_emb.inv_freq = self.rotary_emb.frequencies()
            self.rotary_emb.original_inv_freq = self.rotary_emb.inv_freq.clone()

    def forward(self, pixels, sizes, layer):
        patches = self.patch_conv(pixels.to(self.patch_conv.weight))
        depth = len(self.transformer.layers)
        if layer < 0:
            layer += depth + 1
        if not 0 <= layer <= depth:
            raise ValueError("vision_feature_layer exceeds Pixtral tower depth")
        outputs = []
        for patch, (height, width) in zip(patches, sizes, strict=True):
            h, w = height // self.patch_conv.stride[0], width // self.patch_conv.stride[1]
            if not (0 < h <= patch.size(1) and 0 < w <= patch.size(2)):
                raise ValueError("image_sizes exceeds the available Pixtral image patches")
            x = self.ln_pre(patch[:, :h, :w].flatten(1).T.unsqueeze(0))
            positions = torch.cartesian_prod(torch.arange(h, device=x.device), torch.arange(w, device=x.device))
            rotation = self.rotary_emb(x, positions)
            for block in self.transformer.layers[:layer]:
                x = block(x, rotation)
            outputs.append(x.squeeze(0))
        return torch.cat(outputs)


def _build_pixtral(config, text):
    vision = dict(config["vision_config"])
    if vision.get("model_type", "pixtral") != "pixtral":
        raise ValueError("Expected a Pixtral vision configuration")
    vision.setdefault("channels", 3)
    vision.setdefault("hidden_act", "gelu")
    vision["head_dim"] = vision["hidden_size"] // vision["attention_heads"]
    vision.setdefault("rope_parameters", {"rope_theta": vision.get("rope_theta", 10000.0)})
    args = SimpleNamespace(
        vision_config=SimpleNamespace(**vision),
        text_config=SimpleNamespace(**text),
        spatial_merge_size=config.get("spatial_merge_size", 2),
        vision_feature_layer=config.get("vision_feature_layer", -1),
        projector_hidden_act=config.get("projector_hidden_act", "gelu"),
        multimodal_projector_bias=config.get("multimodal_projector_bias", False),
    )
    return _PixtralVision(args.vision_config), Mistral3MultiModalProjector(args)


def _pixtral_image_features(vision, projector, pixel_values, sizes, layer):
    if isinstance(layer, (tuple, list)) and len(layer) == 1:
        layer = layer[0]
    if not isinstance(layer, int):
        raise ValueError("Pixtral spatial patch merger expects a single feature layer")
    return projector(vision(pixel_values, sizes, layer), sizes)


class StandaloneMistral3(_ImageTokenDecoder):
    vision_options = frozenset({"image_sizes", "vision_feature_layer"})

    @staticmethod
    def normalize_checkpoint_index(index):
        index = rename_checkpoint_keys(
            index, lambda name: name.replace(".feed_forward.", ".mlp."), "Mistral3",
        )
        return _normalize_image_checkpoint_prefixes(index)

    def __init__(self, config):
        super().__init__()
        text = dict(config["text_config"])
        if text.get("model_type", "mistral") != "mistral":
            raise ValueError("Standalone Mistral 3 requires Mistral text")
        text.update(model_type="mistral", quantization_config=config.get("quantization_config"))
        self.tied_weights = bool(text.get("tie_word_embeddings", config.get("tie_word_embeddings", False)))
        text["tie_word_embeddings"] = self.tied_weights
        text.setdefault("rms_norm_eps", 1e-5)
        self.feature_layer = config.get("vision_feature_layer", -1)
        self.image_token_id = config.get("image_token_id", config.get("image_token_index", 10))
        self.config = dict(config)
        self.model = nn.Module()
        self.model.vision_tower, self.model.multi_modal_projector = _build_pixtral(config, text)
        self._attach_decoder(text, StandaloneMistral)

    def initialize_runtime_buffers(self, device):
        self.model.vision_tower.initialize_runtime_buffers(device)

    def get_image_features(self, pixel_values, image_sizes, vision_feature_layer=None):
        sizes = torch.as_tensor(image_sizes).tolist()
        layer = self.feature_layer if vision_feature_layer is None else vision_feature_layer
        return _pixtral_image_features(
            self.model.vision_tower, self.model.multi_modal_projector, pixel_values, sizes, layer,
        ).unsqueeze(0)
