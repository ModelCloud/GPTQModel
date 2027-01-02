# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Text-conditioned patch detection on dual CLIP encoders."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA

from ..d_fine.decoder import RegressionHead
from ..model_entry import TypedModelBase
from ..native.clip.modeling_clip import (
    CLIPModel,
    CLIPOutput,
    CLIPTextModel,
    CLIPVisionModel,
    image_text_contrastive_loss,
)
from ..runtime import ModelOutput, can_return_tuple
from .checkpoint import encoder_checkpoint_key, normalize_checkpoint_state
from .configuration import OwlViTConfig, OwlViTTextConfig, OwlViTVisionConfig


@dataclass
class OwlViTObjectDetectionOutput(ModelOutput):
    logits: torch.Tensor | None = None
    objectness_logits: torch.Tensor | None = None
    pred_boxes: torch.Tensor | None = None
    text_embeds: torch.Tensor | None = None
    image_embeds: torch.Tensor | None = None
    class_embeds: torch.Tensor | None = None
    text_model_output: ModelOutput | None = None
    vision_model_output: ModelOutput | None = None


@dataclass
class OwlViTImageGuidedDetectionOutput(ModelOutput):
    logits: torch.Tensor | None = None
    image_embeds: torch.Tensor | None = None
    query_image_embeds: torch.Tensor | None = None
    target_pred_boxes: torch.Tensor | None = None
    query_pred_boxes: torch.Tensor | None = None
    class_embeds: torch.Tensor | None = None
    vision_model_output: ModelOutput | None = None


class OwlViTBoxHead(RegressionHead):
    activation = staticmethod(F.gelu)

    def __init__(self, hidden_size, output_dim=4):
        super().__init__(hidden_size, hidden_size, output_dim, 3)


class OwlViTClassHead(nn.Module):
    def __init__(self, width, query_dim):
        super().__init__()
        self.dense0 = nn.Linear(width, query_dim)
        self.logit_shift = nn.Linear(width, 1)
        self.logit_scale = nn.Linear(width, 1)

    def forward(self, features, queries, mask):
        patches = self.dense0(features)
        patches = patches / (patches.norm(dim=-1, keepdim=True) + 1e-6)
        queries = queries / (queries.norm(dim=-1, keepdim=True) + 1e-6)
        similarities = patches @ queries.transpose(1, 2)
        scale = F.elu(self.logit_scale(features)) + 1
        scores = (similarities + self.logit_shift(features)) * scale
        return scores.masked_fill(~mask[:, None], torch.finfo(scores.dtype).min), patches


def _box_bias(grid, device):
    # Patch coordinates use the lower-right corner. Saturate unit coordinates
    # smoothly so that the final row and column still accept residuals.
    height, width = grid
    y, x = torch.meshgrid(torch.arange(1, height + 1, device=device),
                          torch.arange(1, width + 1, device=device), indexing="ij")
    priors = torch.stack((x / width, y / height, torch.ones_like(x) / width, torch.ones_like(y) / height), dim=-1)
    return (torch.log(priors + 1e-4) - torch.log(1 - priors + 1e-4)).flatten(0, 1)


class OwlViTForObjectDetection(TypedModelBase):
    config_class = OwlViTConfig
    base_model_prefix = "owlvit"
    main_input_name = "pixel_values"
    input_modalities = ("image", "text")
    attn_features = SDPA
    _normalize_checkpoint_state_dict = staticmethod(normalize_checkpoint_state)

    def __init__(self, config):
        super().__init__(config)
        if config.projection_dim != config.text_config.hidden_size:
            raise ValueError("OWL detector queries require a projection matching the text width")
        self.owlvit = CLIPModel(config)
        # OWL pools at the largest token ID, matching the legacy CLIP pooling mode.
        self.owlvit.text_model.eos_token_id = 2
        width = config.vision_config.hidden_size
        self.layer_norm = nn.LayerNorm(width, eps=config.vision_config.layer_norm_eps)
        self.class_head = OwlViTClassHead(width, config.projection_dim)
        self.box_head = OwlViTBoxHead(width)
        self.objectness_head = self._make_objectness_head(width)
        self.post_init()

    def get_input_embeddings(self):
        return self.owlvit.text_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.owlvit.text_model.set_input_embeddings(value)

    def _make_objectness_head(self, width):
        return None

    def _image_grid(self, pixels, interpolate):
        vision = self.owlvit.vision_model(pixels, interpolate_pos_encoding=interpolate)
        tokens = self.owlvit.vision_model.final_layernorm(vision.last_hidden_state)
        features = self.layer_norm(tokens[:, 1:] * tokens[:, :1])
        patch = self.config.vision_config.patch_size
        grid = tuple(size // patch for size in pixels.shape[-2:])
        return features, grid, vision

    def _boxes(self, features, grid):
        boxes = self.box_head(features)
        return (boxes + _box_bias(grid, boxes.device).to(boxes.dtype)).sigmoid()

    @staticmethod
    def _query_patch(boxes, embeddings, features):
        # Among boxes covering most of the exemplar, favor unusual patch content.
        center, size = boxes.float().chunk(2, dim=-1)
        start, end = center - size / 2, center + size / 2
        intersection = (end.clamp(max=1) - start.clamp(min=0)).prod(-1)
        overlap = intersection / (1 + size.prod(-1) - intersection)
        candidates = overlap >= 0.8 * overlap.amax(1, keepdim=True)
        affinity = (embeddings * embeddings.mean(1, keepdim=True)).sum(-1)
        best = affinity.masked_fill(~candidates, torch.inf).argmin(1)
        return embeddings[torch.arange(len(best), device=best.device), best].unsqueeze(1)

    @can_return_tuple
    def image_guided_detection(self, pixel_values, query_pixel_values, interpolate_pos_encoding=False):
        if not len(pixel_values) or len(pixel_values) != len(query_pixel_values):
            raise ValueError("Provide one query image per target image")
        query, query_grid, _ = self._image_grid(query_pixel_values, interpolate_pos_encoding)
        query_boxes = self._boxes(query, query_grid)
        prompts = self._query_patch(query_boxes, self.class_head.dense0(query), query)
        features, grid, vision = self._image_grid(pixel_values, interpolate_pos_encoding)
        mask = torch.ones(prompts.shape[:2], dtype=torch.bool, device=prompts.device)
        logits, classes = self.class_head(features, prompts, mask)
        return OwlViTImageGuidedDetectionOutput(
            logits=logits, target_pred_boxes=self._boxes(features, grid), query_pred_boxes=query_boxes,
            image_embeds=features.unflatten(1, grid), query_image_embeds=query.unflatten(1, query_grid),
            class_embeds=classes, vision_model_output=vision,
        )

    @can_return_tuple
    def forward(self, input_ids, pixel_values, attention_mask=None, interpolate_pos_encoding=False, use_cache=False):
        batch = pixel_values.size(0)
        if not batch or input_ids.ndim != 2 or not input_ids.numel() or input_ids.size(0) % batch:
            raise ValueError("Provide the same positive number of text queries per image")
        features, grid, vision = self._image_grid(pixel_values, interpolate_pos_encoding)
        text = self.owlvit.text_model(input_ids, attention_mask=attention_mask)
        queries = F.normalize(self.owlvit.text_projection(text.pooler_output), dim=-1).unflatten(0, (batch, -1))
        mask = input_ids[:, 0].gt(0).reshape(batch, -1)
        logits, classes = self.class_head(features, queries, mask)
        return OwlViTObjectDetectionOutput(
            logits=logits, pred_boxes=self._boxes(features, grid),
            objectness_logits=None if self.objectness_head is None else self.objectness_head(features.detach()).squeeze(-1),
            text_embeds=queries, class_embeds=classes,
            image_embeds=features.unflatten(1, grid), text_model_output=text, vision_model_output=vision,
        )


class OwlViTVisionModel(TypedModelBase):
    config_class = OwlViTVisionConfig
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        self.vision_model = CLIPVisionModel(config)
        self.post_init()

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return normalize_checkpoint_state(state_dict, encoder_checkpoint_key)

    def get_input_embeddings(self):
        return self.vision_model.embeddings.patch_embedding

    def forward(self, pixel_values, interpolate_pos_encoding=False, **kwargs):
        return self.vision_model(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding, **kwargs)


class OwlViTTextModel(TypedModelBase):
    config_class = OwlViTTextConfig
    input_modalities = ("text",)
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        self.text_model = CLIPTextModel(config)
        # OWL pools at the maximum token ID even with modern EOS metadata.
        self.text_model.eos_token_id = 2
        self.post_init()

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return normalize_checkpoint_state(state_dict, encoder_checkpoint_key)

    def get_input_embeddings(self):
        return self.text_model.embeddings.token_embedding

    def forward(self, input_ids, attention_mask=None, position_ids=None, **kwargs):
        return self.text_model(input_ids, attention_mask=attention_mask, position_ids=position_ids, **kwargs)


class OwlViTModel(CLIPModel):
    config_class = OwlViTConfig
    base_model_prefix = "owlvit"
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        self.text_model.eos_token_id = 2

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        return normalize_checkpoint_state(state_dict, encoder_checkpoint_key)

    def get_input_embeddings(self):
        return self.text_model.get_input_embeddings()

    @can_return_tuple
    def forward(self, input_ids, pixel_values, attention_mask=None, position_ids=None, return_loss=False,
                interpolate_pos_encoding=False, **kwargs):
        # OWL exposes both unprojected tower outputs alongside the normalized embeddings.
        vision = self.vision_model(pixel_values, interpolate_pos_encoding, return_dict=True, **kwargs)
        text = self.text_model(input_ids, attention_mask, position_ids, return_dict=True, **kwargs)
        images = F.normalize(self.visual_projection(vision.pooler_output), dim=-1)
        words = F.normalize(self.text_projection(text.pooler_output), dim=-1)
        scores = (words @ images.to(words.device).T) * self.logit_scale.exp().to(words.device)
        return CLIPOutput(
            image_text_contrastive_loss(scores) if return_loss else None,
            scores.T, scores, words, images, text, vision,
        )
