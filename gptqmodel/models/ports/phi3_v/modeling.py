# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Phi-3 Vision combines tiled CLIP features with the native Phi-3 decoder."""

import torch
from torch import nn

from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.clip.configuration_clip import CLIPVisionConfig
from ..native.clip.modeling_clip import CLIPVisionModel
from ..native.phi3.configuration_phi3 import Phi3Config
from ..native.phi3.modeling_phi3 import Phi3ForCausalLM


class Phi3VConfig(Phi3Config):
    model_type = "phi3_v"

    def __post_init__(self, **kwargs):
        vision = kwargs.pop("vision_config", None)
        super().__post_init__(**kwargs)
        if isinstance(vision, dict):
            vision = CLIPVisionConfig(**vision)
        self.vision_config = vision or CLIPVisionConfig(
            hidden_size=1024, intermediate_size=4096, num_hidden_layers=24,
            num_attention_heads=16, image_size=336, patch_size=14,
        )
        cfg = self.vision_config
        if cfg.image_size % (2 * cfg.patch_size) or cfg.layers_hidden < 2:
            raise ValueError("Phi-3 Vision requires an even patch grid and at least two CLIP layers")


class ImageEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        vision = config.vision_config
        self.vision_model = CLIPVisionModel(vision)
        self.size = vision.image_size
        self.side = self.size // (2 * vision.patch_size)
        width = 4 * vision.hidden_size
        self.image_newline = nn.Parameter(torch.zeros(1, 1, 1, width))
        self.image_separator = nn.Parameter(torch.zeros(1, 1, width))
        self.projector = nn.Sequential(
            nn.Linear(width, config.hidden_size), nn.GELU(), nn.Linear(config.hidden_size, config.hidden_size)
        )

    def _rows(self, blocks, height, width):
        # Each tile contributes a square of merged patches. Interleave tile
        # and patch coordinates before appending exactly one newline per row.
        side = self.side
        grid = blocks.reshape(height, width, side, side, -1).transpose(1, 2)
        grid = grid.reshape(1, height * side, width * side, -1)
        newline = self.image_newline.expand(1, height * side, 1, -1)
        return torch.cat((grid, newline), dim=2).flatten(1, 2)

    def forward(self, pixel_values, image_sizes):
        if pixel_values.ndim != 5 or image_sizes.shape != (pixel_values.shape[0], 2):
            raise ValueError("Expected [images, crops, channels, height, width] and one size per image")
        spans = []
        crops = []
        for pixels, (height, width) in zip(pixel_values, image_sizes.tolist()):
            if height <= 0 or width <= 0 or height % self.size or width % self.size:
                raise ValueError("Image sizes must be positive multiples of the CLIP crop size")
            h, w = height // self.size, width // self.size
            if len(pixels) < 1 + h * w:
                raise ValueError("Missing global or local image crops")
            spans.append((h, w))
            crops.append(pixels[:1 + h * w])
        tower = self.vision_model
        pixels = torch.cat(crops).to(tower.embeddings.patch_embedding.weight)
        hidden = tower.pre_layrnorm(tower.embeddings(pixels))
        for index in range(len(tower.encoder.layers) - 1):
            hidden = tower.encoder.layers[index](hidden, attention_mask=None, is_causal=False)
        patches = hidden[:, 1:].reshape(len(pixels), self.side, 2, self.side, 2, -1)
        blocks = patches.transpose(2, 3).flatten(3)
        outputs = []
        offset = 0
        for h, w in spans:
            end = offset + 1 + h * w
            local = self._rows(blocks[offset + 1:end], h, w)
            overview = self._rows(blocks[offset:offset + 1], 1, 1)
            outputs.append(self.projector(torch.cat((local, self.image_separator, overview), dim=1))[0])
            offset = end
        return outputs


class Phi3VForCausalLM(Phi3ForCausalLM):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True)
    text_traits = PAGED_TEXT
    config_class = Phi3VConfig
    input_modalities = ("text", "image")

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = ImageEmbedding(config)
        self.post_init()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                pixel_values=None, image_sizes=None, labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        if pixel_values is not None:
            if input_ids is None or inputs_embeds is not None or image_sizes is None:
                raise ValueError("Image inputs require input_ids and image_sizes")
            features = self.vision_tower(pixel_values, image_sizes)
            if input_ids.min() < -len(features):
                raise ValueError("Image placeholder refers to an absent image")
            inputs_embeds = self.get_input_embeddings()(input_ids.clamp_min(0))
            for index, tokens in enumerate(features, 1):
                mask = input_ids == -index
                if mask.sum() != len(tokens):
                    raise ValueError(f"Image {index} placeholder count does not match its projected features")
                inputs_embeds[mask] = tokens.to(inputs_embeds)
            input_ids = None
        return super().forward(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                               cache=cache, inputs_embeds=inputs_embeds, labels=labels, use_cache=use_cache,
                               logits_to_keep=logits_to_keep, **kwargs)

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        inputs = super().prepare_inputs_for_generation(input_ids, **kwargs)
        cache = inputs.get("cache")
        if cache is not None and cache.get_seq_length():
            inputs.pop("pixel_values", None)
            inputs.pop("image_sizes", None)
        return inputs
