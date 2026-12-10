# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Nemotron-Labs Diffusion with prepared Pixtral image tensors."""

import torch

from .llava import _ImageTokenDecoder
from .mistral3 import _build_pixtral, _pixtral_image_features
from .nemotron_labs_diffusion import StandaloneNemotronLabsDiffusion


class StandaloneNemotronLabsDiffusionVLM(StandaloneNemotronLabsDiffusion):
    family = "nemotron_labs_diffusion_vlm"
    diffusion_processor_inputs = frozenset({"pixel_values", "image_sizes"})
    processor_options = diffusion_processor_inputs
    seed_causal_blocks = False
    count_block_commits = False
    truncate_at_eos = False

    def __init__(self, config):
        if not isinstance(config.get("vision_config"), dict):
            raise ValueError("Nemotron-Labs Diffusion VLM requires a Pixtral vision configuration")
        super().__init__(config)
        self.image_token_id = config.get("image_token_id", 19)
        if type(self.image_token_id) is not int or not 0 <= self.image_token_id < self.config["vocab_size"]:
            raise ValueError("Nemotron-Labs Diffusion VLM requires a valid image_token_id")
        self.feature_layer = config.get("vision_feature_layer", -1)
        self.model.vision_tower, self.model.multi_modal_projector = _build_pixtral(self.config, self.config)

    def initialize_runtime_buffers(self, device):
        self.model.vision_tower.initialize_runtime_buffers(device)

    def get_image_features(self, pixel_values, image_sizes):
        sizes = torch.as_tensor(image_sizes)
        if not isinstance(pixel_values, torch.Tensor) or pixel_values.ndim != 4 or not pixel_values.is_floating_point():
            raise ValueError("pixel_values must contain rank-four floating-point Pixtral images")
        if sizes.shape != (pixel_values.size(0), 2) or sizes.is_floating_point() or sizes.dtype == torch.bool:
            raise ValueError("image_sizes must give one (height, width) integer pair per Pixtral image")
        if not sizes.numel():
            raise ValueError("Prepared Pixtral input must contain at least one image")
        return _pixtral_image_features(
            self.model.vision_tower, self.model.multi_modal_projector, pixel_values, sizes.tolist(), self.feature_layer,
        )

    def media_embeddings(self, input_ids, pixel_values=None, image_sizes=None):
        if not self._processor_inputs(pixel_values, image_sizes):
            return None
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
            raise ValueError("Prepared Pixtral images require a rank-two tensor of token IDs")
        slots = input_ids == self.image_token_id
        sizes = torch.as_tensor(image_sizes)
        features = self.get_image_features(pixel_values, sizes)
        merger = self.model.multi_modal_projector.patch_merger
        counts = (sizes // (merger.patch_size * merger.spatial_merge_size)).prod(-1).tolist()
        _ImageTokenDecoder.validate_media_groups(
            slots, counts, "Image placeholders and prepared images must belong to the same request rows",
        )
        return _ImageTokenDecoder.merge_features(self.encoder.embed_tokens(input_ids), slots, features)

    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, cache=None, use_cache=False,
        *, inputs_embeds=None, diffusion_lm=None, use_causal_mask=False, pixel_values=None, image_sizes=None,
    ):
        if pixel_values is not None or image_sizes is not None:
            if inputs_embeds is not None:
                raise ValueError("Prepared Pixtral images require token IDs")
            if cache is not None and cache.get_seq_length():
                raise ValueError("Prepared Pixtral images must be supplied during prompt prefill")
            input_ids, inputs_embeds = None, self.media_embeddings(input_ids, pixel_values, image_sizes)
        return super().forward(
            input_ids, attention_mask, position_ids, cache, use_cache, inputs_embeds=inputs_embeds,
            diffusion_lm=diffusion_lm, use_causal_mask=use_causal_mask,
        )
