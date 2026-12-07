# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Visual prompt preparation for wrappers that delegate generation to a text decoder."""


class VisualPrompt:
    def __init__(self, model, decoder, media_tokens=()):
        self.model = model
        self.decoder = decoder
        self.media_tokens = media_tokens

    @classmethod
    def from_model(cls, model):
        kind = model.config.model_type
        if kind == "llava_qwen2" and hasattr(model, "prepare_inputs_labels_for_multimodal"):
            from gptqmodel.models.ports.llava_qwen2.multimodal import IMAGE_TOKEN_INDEX

            return _LlavaQwenPrompt(model, model, (IMAGE_TOKEN_INDEX,))
        if kind == "internvl_chat" and hasattr(model, "_image_embeddings"):
            return _InternVLChatPrompt(model, model.language_model)
        if kind == "minicpmv" and hasattr(model, "get_vllm_embedding"):
            return _MiniCPMVPrompt(model, model.llm)
        if kind in {"openvla", "prismatic"} and hasattr(model, "_multimodal_inputs"):
            return cls(model, model.language_model)
        if kind == "ovis" and hasattr(model, "llm"):
            from gptqmodel.models.ports.ovis.configuration_ovis import (
                IMAGE_ATOM_ID,
                IMAGE_INDICATOR_IDS,
                IMAGE_TOKEN_ID,
            )

            tokens = (IMAGE_ATOM_ID, *IMAGE_INDICATOR_IDS) if model.config.ovis_version == "1.6" else (IMAGE_TOKEN_ID,)
            return cls(model, model.llm, tokens)
        if kind in {"ovis2_5", "ovis2_6_moe", "ovis2_6_next"} and hasattr(model, "llm"):
            if kind == "ovis2_5":
                from gptqmodel.models.ports.ovis2_5.vision_ovis2_5 import INDICATOR_IDS, VISUAL_ATOM_ID
            else:
                from gptqmodel.models.ports.ovis2_6_moe.vision import INDICATOR_IDS, VISUAL_ATOM_ID
            return cls(model, model.llm, (VISUAL_ATOM_ID, *INDICATOR_IDS))
        return None

    def prepare(self, input_ids, values, default_mask):
        """Prepare the decoder inputs once; return the resulting physical prompt length."""
        mask = values.get("attention_mask")
        kind = self.model.config.model_type
        pixels = values.pop("pixel_values", None)
        if kind in {"openvla", "prismatic"}:
            if mask is None:
                mask = default_mask
            embeds = values.get("inputs_embeds")
            if pixels is not None:
                embeds, mask, _, positions, _ = self.model._multimodal_inputs(
                    None if embeds is not None else input_ids, embeds, pixels, mask, None, values.get("position_ids")
                )
                values["position_ids"] = positions
        elif kind == "ovis":
            _, embeds, _, mask = self.model.merge_multimodal(input_ids, mask, pixel_values=pixels, left_padding=True)
        else:
            if mask is None:
                pad_id = self.model.config.llm_config.pad_token_id
                mask = input_ids.ne(pad_id) if pad_id is not None else default_mask
            args = {"grid_thws": values.pop("grid_thws", None)}
            if kind == "ovis2_5":
                for key in ("image_grid_thw", "pixel_values_videos", "video_grid_thw"):
                    args[key] = values.pop(key, None)
            embeds = self.model.merge_multimodal(input_ids, pixel_values=pixels, **args)
        values["attention_mask"] = mask
        if embeds is not None:
            values["inputs_embeds"] = embeds
            return embeds.size(1)
        return input_ids.size(1)


class _LlavaQwenPrompt(VisualPrompt):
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


class _InternVLChatPrompt(VisualPrompt):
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


class _MiniCPMVPrompt(VisualPrompt):
    def prepare(self, input_ids, values, default_mask):
        data = {
            name: values.pop(name, None)
            for name in ("pixel_values", "image_bound", "tgt_sizes", "temporal_ids", "vision_hidden_states")
        }
        values.pop("image_sizes", None)
        embeds, _ = self.model.get_vllm_embedding({"input_ids": input_ids, **data})
        values["inputs_embeds"] = embeds
        return embeds.size(1)
