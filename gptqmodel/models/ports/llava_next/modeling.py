# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Any-resolution image conditioning using the native LLaVA decoder."""

import torch
from torch import nn

from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.llava.configuration_llava import LlavaConfig
from ..native.llava.modeling_llava import LlavaForConditionalGeneration, LlavaModel
from ..runtime import BaseModelOutputWithPooling
from .geometry import content_slices, tile_grid


class LlavaNextConfig(LlavaConfig):
    model_type = "llava_next"
    image_grid_pinpoints: list[list[int]] | None = None
    use_image_newline_parameter: bool = True

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        if self.image_grid_pinpoints is None:
            size = self.vision_config.image_size
            self.image_grid_pinpoints = [[size * h, size * w] for h, w in ((1, 2), (2, 1), (2, 2), (3, 1), (1, 3))]


class LlavaNextModel(LlavaModel):
    image_inputs = EncoderInputTraits("pixel_values", ("vision_feature_layer", "vision_feature_select_strategy", "image_sizes"))

    config_class = LlavaNextConfig

    def __init__(self, config):
        super().__init__(config)
        self.image_newline = (
            nn.Parameter(torch.zeros(config.text_config.hidden_size)) if config.use_image_newline_parameter else None
        )

    def _project_tiles(self, pixel_values, feature_layer, strategy):
        return torch.stack(super().get_image_features(pixel_values, feature_layer, strategy).pooler_output)

    def get_image_features(self, pixel_values, vision_feature_layer=None, vision_feature_select_strategy=None,
                           image_sizes=None, **kwargs):
        if image_sizes is None or pixel_values.ndim not in (4, 5):
            raise ValueError("Supply image_sizes and a flattened or padded batch of LLaVA-NeXT tiles")
        sizes = torch.as_tensor(image_sizes).tolist()
        tile = self.config.vision_config.image_size
        patches = tile // self.config.vision_config.patch_size
        grids = [tile_grid(size, self.config.image_grid_pinpoints, tile) for size in sizes]
        counts = [1 + h * w for h, w in grids]
        if not counts:
            raise ValueError("Supply at least one image")
        if pixel_values.ndim == 5:
            if pixel_values.size(0) != len(counts) or pixel_values.size(1) < max(counts):
                raise ValueError("Image sizes do not match the padded tile tensor")
            pixel_values = torch.cat([pixels[:n] for pixels, n in zip(pixel_values, counts, strict=True)])
        elif pixel_values.size(0) != sum(counts):
            raise ValueError("Image sizes do not match the flattened tile tensor")
        # The CLIP class token has no location in the spatial grid. Preserve it
        # on the overview tile for feature selection strategies that request it.
        strategy = vision_feature_select_strategy or self.config.vision_feature_select_strategy
        projected = self._project_tiles(pixel_values, vision_feature_layer, strategy)
        packed = []
        for group, size, (rows, cols) in zip(projected.split(counts), sizes, grids, strict=True):
            base, tiles = group[0], group[1:]
            if strategy == "full":
                tiles = tiles[:, 1:]
            spatial = tiles.reshape(rows, cols, patches, patches, -1).permute(0, 2, 1, 3, 4)
            spatial = spatial.flatten(0, 1).flatten(1, 2)
            y, x = content_slices(size, spatial.shape[0], spatial.shape[1])
            spatial = spatial[y, x]
            if self.image_newline is not None:
                newline = self.image_newline.to(spatial).view(1, 1, -1).expand(spatial.shape[0], 1, -1)
                spatial = torch.cat((spatial, newline), dim=1)
            packed.append(torch.cat((base, spatial.flatten(0, 1)), dim=0))
        return BaseModelOutputWithPooling(pooler_output=packed)


class LlavaNextForConditionalGeneration(LlavaForConditionalGeneration):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = LlavaNextConfig
    decoder_type = LlavaNextModel


def checkpoint_key(key):
    prefixes = {
        "image_newline": "model.image_newline",
        "language_model.lm_head.": "lm_head.",
        "language_model.model.": "model.language_model.",
        "vision_tower.vision_model.": "model.vision_tower.",
        "model.vision_tower.vision_model.": "model.vision_tower.",
        "multi_modal_projector.": "model.multi_modal_projector.",
    }
    for source, target in prefixes.items():
        if key.startswith(source):
            key = target + key.removeprefix(source)
            break
    aliases = {
        "embed_tokens": "token_embedding", "post_layernorm": "final_layernorm",
        "q_proj": "q", "k_proj": "k", "v_proj": "v", "o_proj": "out", "out_proj": "out",
        "fc1": "up", "fc2": "down", "gate_proj": "gate", "up_proj": "up", "down_proj": "down",
        "layer_norm1": "input_layernorm", "layer_norm2": "post_attn_layernorm",
    }
    return ".".join(aliases.get(part, part) for part in key.split("."))
