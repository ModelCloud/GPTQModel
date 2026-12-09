# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Molmo3 packed text decoding conditioned on prepared image or video crops."""

from types import SimpleNamespace

import torch
from torch import nn

from .gemma3_vision import vision_block_masks
from .llama import StandaloneQwen3
from .llava import _ImageTokenDecoder
from .model_config import _positive_float, _positive_int
from .molmo3_checkpoint import GROUNDING_KEYS, normalize_molmo3_index
from .molmo3_vision import (
    MolmoMediaProjector,
    MolmoVision,
    PatchPositions,
    projector_settings,
    vision_blocks,
    vision_settings,
)


class StandaloneMolmo3(_ImageTokenDecoder):
    family = "molmo3"
    auxiliary_tensor_keys = GROUNDING_KEYS
    vision_options = frozenset({
        "image_token_pooling", "image_grids", "image_position_ids", "image_num_crops", "mm_token_type_ids",
        "grounding_indices",
    })

    def __init__(self, config):
        super().__init__()
        if config.get("model_type") != self.family or config.get("architectures") not in (
            None, [], ["Molmo3ForConditionalGeneration"],
        ):
            raise ValueError("Expected Molmo3ForConditionalGeneration")
        text = dict(config.get("text_config") or {})
        if text.get("model_type", "molmo3_text") != "molmo3_text" or text.get("qk_norm_type", "qwen3") != "qwen3":
            raise ValueError("Molmo3 requires a Qwen3-normalized text decoder")
        if text.get("attention_bias", False):
            raise ValueError("Molmo3 checkpoints use bias-free text projections")
        text.update(model_type="qwen3", quantization_config=config.get("quantization_config"))
        text.setdefault("rope_parameters", {"rope_type": "default", "rope_theta": 5000000.0})
        text.pop("architectures", None)
        self.config = config.copy()
        self.model = nn.Module()
        decoder = self._attach_decoder(text, StandaloneQwen3)
        if any(window is not None for window in decoder.layer_windows):
            raise ValueError("Molmo3 requires full attention in every decoder layer")
        self.image_token_id = config.get("image_patch_id", 151938)
        self.low_res_token_id = config.get("image_low_res_id", 151942)
        if any(type(i) is not int or not 0 <= i < text["vocab_size"] for i in (self.image_token_id, self.low_res_token_id)):
            raise ValueError("Molmo3 visual token IDs must lie within the checkpoint vocabulary")
        vision = vision_settings(config.get("vision_config") or {})
        adapter = projector_settings(config.get("adapter_config") or {}, text["hidden_size"])
        depths = adapter["vision_feature_layer"]
        self.model.vision_tower = MolmoVision(vision, depths)
        width = vision["hidden_size"] * len(depths)
        position_width = _positive_int(config.get("patch_position_embedding_size", 512), "patch_position_embedding_size")
        if position_width % 2:
            raise ValueError("Molmo3 patch position embeddings require an even width")
        rope = (config.get("rope_parameters") or {}).get("patch_position", {})
        theta = _positive_float(rope.get("rope_theta", config.get("patch_rope_theta", 10000.0)), "patch_rope_theta")
        self.model.patch_position_embedding = PatchPositions(SimpleNamespace(
            patch_position_embedding_size=position_width, patch_rope_theta=theta,
        ), width)
        self.model.multi_modal_projector = MolmoMediaProjector(adapter, width, text["hidden_size"])
        self.eval()

    def normalize_checkpoint_index(self, index):
        return normalize_molmo3_index(index, self.calibration_decoder.config)

    @staticmethod
    def _integer_tensor(value):
        return isinstance(value, torch.Tensor) and value.dtype in (torch.int32, torch.int64)

    def get_image_features(self, pixel_values, image_token_pooling, image_grids, image_position_ids, image_num_crops=None):
        tower = self.model.vision_tower
        projector = self.model.multi_modal_projector
        if (
            not isinstance(pixel_values, torch.Tensor) or not pixel_values.is_floating_point()
            or pixel_values.ndim != 3 or pixel_values.shape[1:] != (tower.patch_count, tower.patch_width)
            or not pixel_values.size(0)
        ):
            raise ValueError("Molmo3 pixel_values must contain nonempty [crops, patches, patch_features]")
        if not self._integer_tensor(image_position_ids) or image_position_ids.shape != (*pixel_values.shape[:2], 3):
            raise ValueError("Molmo3 needs three position coordinates for every patch")
        if (
            not self._integer_tensor(image_grids) or image_grids.ndim != 2 or image_grids.size(1) != 4
            or not image_grids.size(0) or bool((image_grids < 0).any())
        ):
            raise ValueError("Molmo3 image_grids must contain [low_height, low_width, height, width] for each visual")
        counts = image_grids[:, :2].long().prod(-1) + image_grids[:, 2:].long().prod(-1)
        if (
            not self._integer_tensor(image_token_pooling) or image_token_pooling.ndim != 2
            or not 0 < image_token_pooling.size(1) <= projector.num_pooling_positions
            or bool((counts <= 0).any()) or int(counts.sum()) != image_token_pooling.size(0)
        ):
            raise ValueError("Molmo3 pooling groups must match the nonempty visual grids")
        if image_num_crops is None and counts.numel() == 1:
            image_num_crops = counts.new_full((1,), pixel_values.size(0))
        if (
            not self._integer_tensor(image_num_crops) or image_num_crops.shape != counts.shape
            or bool((image_num_crops <= 0).any()) or int(image_num_crops.sum()) != pixel_values.size(0)
        ):
            raise ValueError("Molmo3 image_num_crops must partition the supplied crops by visual")
        crops = image_num_crops.to(device=self.device, dtype=torch.long)
        counts = counts.to(device=self.device)
        groups = image_token_pooling.to(device=self.device, dtype=torch.long)
        valid = groups >= 0
        limits = (crops * tower.patch_count).repeat_interleave(counts)
        if bool((groups >= limits[:, None]).any()) or not bool(valid.any(-1).all()):
            raise ValueError("Molmo3 pooling indices must reference patches of the corresponding visual")
        offsets = ((crops.cumsum(0) - crops) * tower.patch_count).repeat_interleave(counts)
        groups = torch.where(valid, groups + offsets[:, None], groups)
        features = tower(pixel_values)
        features = features + self.model.patch_position_embedding(image_position_ids.to(self.device))
        return projector(features, groups), counts.tolist()

    def media_embeddings(
        self, input_ids, pixel_values, image_token_pooling=None, image_grids=None, image_position_ids=None,
        image_num_crops=None, mm_token_type_ids=None, grounding_indices=None,
    ):
        if grounding_indices is not None and (
            not self._integer_tensor(grounding_indices) or grounding_indices.shape != (*input_ids.shape, 3)
            or bool((grounding_indices != -1).any())
        ):
            raise ValueError("Standalone Molmo3 supports token generation without grounding feedback")
        if pixel_values is None:
            if any(value is not None for value in (
                image_token_pooling, image_grids, image_position_ids, image_num_crops, mm_token_type_ids,
            )):
                raise ValueError("Molmo3 visual metadata requires pixel_values")
            return None
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        features, counts = self.get_image_features(
            pixel_values, image_token_pooling, image_grids, image_position_ids, image_num_crops,
        )
        slots = (input_ids == self.image_token_id) | (input_ids == self.low_res_token_id)
        self.validate_media_groups(slots, counts, "Molmo3 visuals must correspond to one prompt each")
        return self.merge_features(self.get_input_embeddings()(input_ids), slots, features)

    def forward(self, input_ids, position_ids=None, attention_mask=None, cache=None, use_cache=False, *, pixel_values=None, **vision):
        types = vision.get("mm_token_type_ids")
        if types is not None:
            if (
                not self._integer_tensor(types) or types.shape != input_ids.shape
                or bool(((types < 0) | (types > 2)).any())
                or (cache is not None and cache.get_seq_length())
            ):
                raise ValueError("Molmo3 type IDs 0, 1, and 2 must describe the complete visual prefill")
            groups = vision_blocks(types.to(input_ids.device))
            attention_mask = vision_block_masks(
                groups >= 0, attention_mask, input_ids.size(1), cache, None, groups=groups,
            )
        return super().forward(
            input_ids, position_ids, attention_mask, cache, use_cache, pixel_values=pixel_values, **vision,
        )
