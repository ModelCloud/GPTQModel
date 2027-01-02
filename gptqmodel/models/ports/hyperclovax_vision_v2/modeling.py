# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compose the HyperCLOVAX decoder with projected image and video patches."""

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT
from gptqmodel_torch.visual_tokens import validate_media_groups

from ..decoder_variants.modeling import HyperCLOVAXModel
from ..model_entry import TypedModelBase
from ..native.deepseek_vl.modeling_deepseek_vl import ImageTokenGeneration
from ..native.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerModel
from ..runtime import (
    GenerationMixin,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    can_return_tuple,
    slice_logits_to_keep,
)
from .checkpoint import checkpoint_key
from .configuration import HyperCLOVAXVisionV2Config


def _checkpoint_state(state):
    normalized = {}
    for name, tensor in state.items():
        owner = checkpoint_key(name)
        if owner in normalized:
            raise ValueError(f"Multiple HyperCLOVAX checkpoint tensors resolve to {owner!r}")
        normalized[owner] = tensor
    return normalized


class HyperCLOVAXVisionV2ModelBase(TypedModelBase):
    config_class = HyperCLOVAXVisionV2Config
    base_model_prefix = "model"
    input_modalities = ("image", "video", "text")
    attn_features = SDPA
    supports_gradient_checkpointing = True
    _normalize_checkpoint_state_dict = staticmethod(_checkpoint_state)


class HyperCLOVAXVisionV2Model(HyperCLOVAXVisionV2ModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw",))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("video_grid_thw",))

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = Qwen2_5_VisionTransformerModel(config.vision_config)
        self.modality_projector = nn.Linear(config.vision_config.out_hidden_size, config.text_config.hidden_size)
        self.language_model = HyperCLOVAXModel(config.text_config)
        self.post_init()

    @can_return_tuple
    def get_image_features(self, pixel_values, image_grid_thw, **kwargs):
        if image_grid_thw is None:
            raise ValueError("HyperCLOVAX visual patches require a temporal-height-width grid")
        pixel_values = pixel_values.to(self.vision_tower.patch_embed.proj.weight)
        output = self.vision_tower(pixel_values, grid_thw=image_grid_thw, return_dict=True, **kwargs)
        projected = self.modality_projector(output.pooler_output)
        sizes = (image_grid_thw.prod(dim=-1) // self.vision_tower.spatial_merge_size**2).tolist()
        output.pooler_output = projected.split(sizes)
        return output

    def get_video_features(self, pixel_values_videos, video_grid_thw, **kwargs):
        return self.get_image_features(pixel_values_videos, video_grid_thw, **kwargs)

    def _fill_media(self, inputs, ids, outputs, modality):
        token_id = getattr(self.config, f"{modality}_token_id")
        if ids is None:
            slots = inputs.eq(self.get_input_embeddings().weight[token_id]).all(dim=-1)
        else:
            slots = ids.eq(token_id)
        features = torch.cat(outputs.pooler_output).to(inputs)
        validate_media_groups(
            slots, (part.size(0) for part in outputs.pooler_output),
            f"HyperCLOVAX {modality} placeholder count must match its projected features",
        )
        return inputs.masked_scatter(slots.unsqueeze(-1), features)

    @can_return_tuple
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
        pixel_values=None, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None,
        mm_encoder_outputs=None, use_cache=None, **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if mm_encoder_outputs is not None and (pixel_values is not None or pixel_values_videos is not None):
            raise ValueError("Supply raw pixels or precomputed visual features")
        inputs = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
        media = mm_encoder_outputs or {}
        image = media.get("image") if pixel_values is None else self.get_image_features(pixel_values, image_grid_thw)
        video = media.get("video") if pixel_values_videos is None else self.get_video_features(
            pixel_values_videos, video_grid_thw,
        )
        for modality, features in (("image", image), ("video", video)):
            if features is not None:
                inputs = self._fill_media(inputs, input_ids, features, modality)
        output = self.language_model(
            inputs_embeds=inputs, attention_mask=attention_mask, position_ids=position_ids,
            cache=cache, use_cache=use_cache, return_dict=True, **kwargs,
        )
        return MultimodalBaseModelOutputWithPast(**output, image_outputs=image, video_outputs=video)


class HyperCLOVAXVisionV2ForConditionalGeneration(ImageTokenGeneration, HyperCLOVAXVisionV2ModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw",))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("video_grid_thw",))

    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    decoder_type = HyperCLOVAXVisionV2Model
    output_type = MultimodalCausalLMOutputWithPast
    accepts_loss_kwargs = False

    def get_image_features(self, pixel_values, image_grid_thw, **kwargs):
        return self.model.get_image_features(pixel_values, image_grid_thw, **kwargs)

    def get_video_features(self, pixel_values_videos, video_grid_thw, **kwargs):
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, **kwargs)

    @can_return_tuple
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
        pixel_values=None, image_grid_thw=None, pixel_values_videos=None, video_grid_thw=None,
        mm_encoder_outputs=None, use_cache=None, labels=None, logits_to_keep=0, **kwargs,
    ):
        result = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, cache=cache,
            inputs_embeds=inputs_embeds, pixel_values=pixel_values, image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos, video_grid_thw=video_grid_thw,
            mm_encoder_outputs=mm_encoder_outputs, use_cache=use_cache, return_dict=True, **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(result.last_hidden_state, logits_to_keep))
        loss = None if labels is None else self.loss_function(
            logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs,
        )
        return self.output_type(
            loss=loss, logits=logits, cache=result.cache, hidden_states=result.hidden_states,
            attentions=result.attentions, image_outputs=result.image_outputs, video_outputs=result.video_outputs,
        )
