# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""LiquidAI's variable-resolution SigLIP2 tower and hybrid LFM2 decoder."""

from types import SimpleNamespace

import torch
from torch import nn

from .activations import ACT2FN
from .deepseek_vl import _SiglipEncoder
from .lfm2 import StandaloneLfm2, export_lfm_mlp_key, normalize_lfm2_mlp_index
from .lfm_config import lfm_tied_embeddings
from .llava import _ImageTokenDecoder, _normalize_image_checkpoint_index
from .siglip2 import Siglip2VisionEmbeddings


class Lfm2VlMultiModalProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.factor = config.downsample_factor
        width = config.vision_config.hidden_size * self.factor**2
        self.layer_norm = nn.LayerNorm(width) if config.projector_use_layernorm else nn.Identity()
        self.linear_1 = nn.Linear(width, config.projector_hidden_size, bias=config.projector_bias)
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(
            config.projector_hidden_size, config.text_config.hidden_size, bias=config.projector_bias
        )

    def pixel_unshuffle(self, hidden_states):
        batch, height, width, channels = hidden_states.shape
        f = self.factor
        blocks = hidden_states.reshape(batch, height // f, f, width // f, f, channels)
        return blocks.transpose(2, 3).reshape(batch, height // f, width // f, channels * f**2)

    def forward(self, image_features):
        tokens = self.layer_norm(self.pixel_unshuffle(image_features))
        return self.linear_2(self.act(self.linear_1(tokens)))

    def project_grids(self, features, spatial_shapes):
        factor = self.factor
        strips = []
        counts = []
        for patches, (height, width) in zip(features, spatial_shapes.tolist()):
            grid = patches[: height * width].reshape(height, width, -1)
            rows = height // factor
            cols = width // factor
            blocks = grid[: rows * factor, : cols * factor].reshape(rows, factor, cols * factor, -1)
            strips.append(blocks.transpose(0, 1).flatten(1, 2))
            counts.append(rows * cols)
        projected = self(torch.cat(strips, dim=1).unsqueeze(0))
        return list(projected.flatten(0, 2).split(counts))


class StandaloneLfm2Vl(_ImageTokenDecoder):
    vision_options = frozenset({"pixel_attention_mask", "spatial_shapes"})
    checkpoint_export_key = staticmethod(export_lfm_mlp_key)

    @staticmethod
    def normalize_checkpoint_index(index):
        return normalize_lfm2_mlp_index(_normalize_image_checkpoint_index(index))

    def __init__(self, config):
        super().__init__()
        text = dict(config["text_config"])
        vision = {
            "layer_norm_eps": 1e-6,
            "channels": 3,
            "hidden_act": "gelu_pytorch_tanh",
            "vision_use_head": True,
            **config["vision_config"],
        }
        if (
            text.get("model_type", "lfm2") != "lfm2"
            or vision.get("model_type", "siglip2_vision_model") != "siglip2_vision_model"
        ):
            raise ValueError("LFM2-VL requires SigLIP2 vision and LFM2 text")
        self.config = dict(config)
        self.image_token_id = config.get("image_token_id", 396)
        self.tied_weights = lfm_tied_embeddings(config)
        text.update(
            model_type="lfm2",
            tie_word_embeddings=self.tied_weights,
            tie_embedding=self.tied_weights,
            quantization_config=config.get("quantization_config"),
        )
        self.model = nn.Module()
        args = SimpleNamespace(
            vision_config=SimpleNamespace(**vision),
            text_config=SimpleNamespace(**text),
            downsample_factor=config.get("downsample_factor", 2),
            projector_use_layernorm=config.get("projector_use_layernorm", True),
            projector_hidden_act=config.get("projector_hidden_act", "gelu"),
            projector_hidden_size=config.get("projector_hidden_size", 2560),
            projector_bias=config.get("projector_bias", True),
        )
        self.model.vision_tower = _SiglipEncoder(vision, embeddings=Siglip2VisionEmbeddings(args.vision_config))
        self.model.multi_modal_projector = Lfm2VlMultiModalProjector(args)
        self._attach_decoder(text, StandaloneLfm2)

    def get_image_features(self, pixel_values, spatial_shapes, pixel_attention_mask):
        tower = self.model.vision_tower
        tokens = tower.embeddings(pixel_values, spatial_shapes)
        features = tower.encode_tokens(tokens, pixel_attention_mask.bool()[:, None, None, :])
        grids = self.model.multi_modal_projector.project_grids(features, spatial_shapes)
        return torch.cat(grids).unsqueeze(0)
