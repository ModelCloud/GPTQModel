# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Visual prompt preparation for wrappers that delegate generation to a text decoder."""

from enum import Enum, auto

from .visual_tokens import (
    LLAVA_IMAGE_TOKEN_INDEX,
    OVIS2_INDICATOR_IDS,
    OVIS2_VISUAL_ATOM_ID,
)


class VisualPreparation(Enum):
    IMAGE_TOKEN_EXPANSION = auto()
    IMAGE_CONTEXT_EMBEDDINGS = auto()
    BOUNDED_IMAGE_EMBEDDINGS = auto()
    PROJECTED_PATCH_INSERTION = auto()
    LEFT_PADDED_MERGE = auto()
    GRID_MERGE = auto()
    IMAGE_VIDEO_GRID_MERGE = auto()


class VisualPrompt:
    def __init__(self, model, decoder, kind, media_tokens=()):
        self.kind = kind
        self.model = model
        self.decoder = decoder
        self.media_tokens = media_tokens

    @classmethod
    def from_model(cls, model, *, execution=None):
        kind = execution.visual if execution else getattr(model, "visual_preparation", None)
        if kind is None:
            return None
        if kind is VisualPreparation.IMAGE_TOKEN_EXPANSION:
            return _ImageTokenExpansion(model, model, kind, (LLAVA_IMAGE_TOKEN_INDEX,))
        if kind is VisualPreparation.IMAGE_CONTEXT_EMBEDDINGS:
            return _ImageContextEmbeddings(model, model.language_model, kind)
        if kind is VisualPreparation.BOUNDED_IMAGE_EMBEDDINGS:
            return _BoundedImageEmbeddings(model, model.llm, kind)
        if kind is VisualPreparation.PROJECTED_PATCH_INSERTION:
            return cls(model, model.language_model, kind)
        if kind is VisualPreparation.LEFT_PADDED_MERGE:
            return cls(model, model.llm, kind, model.visual_media_tokens)
        if kind in (VisualPreparation.GRID_MERGE, VisualPreparation.IMAGE_VIDEO_GRID_MERGE):
            return cls(model, model.llm, kind, (OVIS2_VISUAL_ATOM_ID, *OVIS2_INDICATOR_IDS))
        raise TypeError("visual_preparation must be a VisualPreparation member or None")

    def prepare(self, input_ids, values, default_mask):
        """Prepare the decoder inputs once; return the resulting physical prompt length."""
        mask = values.get("attention_mask")
        kind = self.kind
        pixels = values.pop("pixel_values", None)
        if kind is VisualPreparation.PROJECTED_PATCH_INSERTION:
            if mask is None:
                mask = default_mask
            embeds = values.get("inputs_embeds")
            if pixels is not None:
                embeds, mask, _, positions, _ = self.model._multimodal_inputs(
                    None if embeds is not None else input_ids, embeds, pixels, mask, None, values.get("position_ids")
                )
                values["position_ids"] = positions
        elif kind is VisualPreparation.LEFT_PADDED_MERGE:
            _, embeds, _, mask = self.model.merge_multimodal(input_ids, mask, pixel_values=pixels, left_padding=True)
        else:
            if mask is None:
                pad_id = self.model.config.llm_config.pad_token_id
                mask = input_ids.ne(pad_id) if pad_id is not None else default_mask
            args = {"grid_thws": values.pop("grid_thws", None)}
            if kind is VisualPreparation.IMAGE_VIDEO_GRID_MERGE:
                for key in ("image_grid_thw", "pixel_values_videos", "video_grid_thw"):
                    args[key] = values.pop(key, None)
            embeds = self.model.merge_multimodal(input_ids, pixel_values=pixels, **args)
        values["attention_mask"] = mask
        if embeds is not None:
            values["inputs_embeds"] = embeds
            return embeds.size(1)
        return input_ids.size(1)


class _ImageTokenExpansion(VisualPrompt):
    def prepare(self, input_ids, values, default_mask):
        images = values.pop("images", None)
        mask = values.get("attention_mask")
        if mask is None:
            mask = default_mask
        if images is None:
            values["attention_mask"] = mask
            return input_ids.size(1)
        _, positions, mask, _, embeds, _ = self.model.prepare_inputs_labels_for_multimodal(
            input_ids, values.get("position_ids"), mask, None, None, images, values.pop("image_sizes", None)
        )
        values.update(attention_mask=mask, inputs_embeds=embeds, position_ids=positions)
        return embeds.size(1) if embeds is not None else input_ids.size(1)


class _ImageContextEmbeddings(VisualPrompt):
    def prepare(self, input_ids, values, default_mask):
        embeds = self.model._image_embeddings(
            input_ids,
            values.pop("pixel_values", None),
            values.pop("image_flags", None),
            values.pop("visual_features", None),
            img_context_token_id=values.pop("img_context_token_id", None),
        )
        values["inputs_embeds"] = embeds
        return embeds.size(1)


class _BoundedImageEmbeddings(VisualPrompt):
    def prepare(self, input_ids, values, default_mask):
        data = {
            name: values.pop(name, None)
            for name in ("pixel_values", "image_bound", "tgt_sizes", "temporal_ids", "vision_hidden_states")
        }
        values.pop("image_sizes", None)
        embeds, _ = self.model.get_vllm_embedding({"input_ids": input_ids, **data})
        values["inputs_embeds"] = embeds
        return embeds.size(1)
