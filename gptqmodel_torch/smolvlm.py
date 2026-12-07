# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SmolVLM with masked SigLIP patch encoding and pixel-shuffle projection."""

import math

import torch
from torch import nn

from .deepseek_vl import _SiglipEncoder
from .llava import _ImageTokenDecoder


class _VisionEncoder(_SiglipEncoder):
    def forward(self, pixels, patch_mask):
        proj = self.embeddings.patch_embedding
        tokens = proj(pixels.to(dtype=proj.weight.dtype)).flatten(2).transpose(1, 2)
        height = patch_mask[:, :, 0].sum(-1).clamp_min(1)
        width = patch_mask[:, 0, :].sum(-1).clamp_min(1)
        side = math.isqrt(self.embeddings.position_embedding.num_embeddings)
        buckets = torch.arange(1, side, device=pixels.device).float() / side
        rows = torch.arange(patch_mask.size(1), device=pixels.device)[None] / height[:, None]
        cols = torch.arange(patch_mask.size(2), device=pixels.device)[None] / width[:, None]
        y = torch.bucketize(rows.contiguous(), buckets, right=True)
        x = torch.bucketize(cols.contiguous(), buckets, right=True)
        positions = (y[:, :, None] * side + x[:, None]).masked_fill(~patch_mask, 0)
        tokens = tokens + self.embeddings.position_embedding(positions.flatten(1))
        return self.encode_tokens(tokens, patch_mask.flatten(1)[:, None, None, :])


class _Connector(nn.Module):
    def __init__(self, width, text_width, scale):
        super().__init__()
        self.scale = scale
        self.modality_projection = nn.Module()
        self.modality_projection.proj = nn.Linear(width * scale**2, text_width, bias=False)

    def forward(self, patches):
        images, count, width = patches.shape
        side = math.isqrt(count)
        if side * side != count or side % self.scale:
            raise ValueError("SmolVLM requires a square patch grid divisible by scale_factor")
        merged = side // self.scale
        patches = patches.reshape(images, merged, self.scale, merged, self.scale, width)
        packed = patches.transpose(2, 3).reshape(images, merged * merged, -1)
        return self.modality_projection.proj(packed)


class StandaloneSmolVLM(_ImageTokenDecoder):
    text_backbone_name = "text_model"
    tied_embedding_key = "model.text_model.embed_tokens.weight"
    vision_options = frozenset({"pixel_attention_mask"})

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != "smolvlm" or config.get("architectures") not in (
            None,
            [],
            ["SmolVLMForConditionalGeneration"],
        ):
            raise ValueError("Expected SmolVLMForConditionalGeneration")
        text = {
            "model_type": "llama",
            "hidden_size": 4096,
            "intermediate_size": 11008,
            "num_hidden_layers": 32,
            "num_attention_heads": 32,
            "rms_norm_eps": 1e-5,
            "vocab_size": 32000,
            **(config.get("text_config") or {}),
        }
        vision = {
            "hidden_size": 1152,
            "intermediate_size": 3072,
            "num_hidden_layers": 12,
            "num_attention_heads": 16,
            "num_channels": 3,
            "image_size": 224,
            "patch_size": 32,
            "hidden_act": "gelu_pytorch_tanh",
            "layer_norm_eps": 1e-6,
            **(config.get("vision_config") or {}),
            "vision_use_head": False,
        }
        if text["model_type"] != "llama" or vision.get("model_type", "smolvlm_vision") != "smolvlm_vision":
            raise ValueError("SmolVLM requires SmolVLM vision and a Llama text decoder")
        if text.get("architectures") == ["VLlama3ForCausalLM"] and text.get("is_llama_config") is True:
            # Released SmolVLM2 checkpoints label the nested Llama decoder this way.
            text["architectures"] = ["LlamaForCausalLM"]
        self.config = config.copy()
        self.image_token_id = config.get("image_token_id", 128257)
        self.tied_weights = bool(config.get("tie_word_embeddings", False))
        text["tie_word_embeddings"] = self.tied_weights
        text["quantization_config"] = config.get("quantization_config")
        self.model = nn.Module()
        self.model.vision_model = _VisionEncoder(vision)
        self.model.connector = _Connector(vision["hidden_size"], text["hidden_size"], config.get("scale_factor", 2))
        self._attach_decoder(text)

    def get_image_features(self, pixel_values, pixel_attention_mask=None):
        if pixel_values.ndim != 5:
            raise ValueError("SmolVLM expects [batch, images, channels, height, width] pixel_values")
        batch, images, _, h, w = pixel_values.shape
        if not batch or not images:
            raise ValueError("SmolVLM requires at least one image slot")
        flat = pixel_values.flatten(0, 1)
        keep = flat.ne(0).flatten(1).any(1)
        if not keep.any():
            keep[0] = True
        pixels = flat[keep]
        if pixel_attention_mask is None:
            mask = torch.ones((pixels.size(0), h, w), device=pixels.device, dtype=torch.bool)
        else:
            if pixel_attention_mask.shape != (batch, images, h, w):
                raise ValueError("pixel_attention_mask must match batch, image slots and spatial dimensions")
            mask = pixel_attention_mask.flatten(0, 1)[keep].bool()
        ph, pw = self.model.vision_model.embeddings.patch_embedding.kernel_size
        patch_mask = mask.unfold(1, ph, ph).unfold(2, pw, pw).any(-1).any(-1)
        return self.model.connector(self.model.vision_model(pixels, patch_mask))
