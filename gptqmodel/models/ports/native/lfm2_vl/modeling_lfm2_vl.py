# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from transformers.generation import GenerationMixin
from transformers.utils import can_return_tuple

from gptqmodel_torch.lfm2_vl import Lfm2VlMultiModalProjector

from ...runtime import MultimodalBaseModelOutputWithPast, MultimodalCausalLMOutputWithPast
from ..auto import AutoModel, NativePreTrainedModel
from ..deepseek_vl.modeling_deepseek_vl import ImageTokenDecoder, ImageTokenGeneration
from .configuration_lfm2_vl import Lfm2VlConfig


class Lfm2VlModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    pass


class Lfm2VlCausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    pass


class Lfm2VlPreTrainedModel(NativePreTrainedModel):
    config_class = Lfm2VlConfig
    base_model_prefix = "model"
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    _supports_flex_attn = True
    _supports_attention_backend = True
    _supports_sdpa = True
    _supports_flash_attn = True


class Lfm2VlModel(ImageTokenDecoder, Lfm2VlPreTrainedModel):
    output_type = Lfm2VlModelOutputWithPast

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = AutoModel.from_config(config.vision_config)
        self.multi_modal_projector = Lfm2VlMultiModalProjector(config)
        self.language_model = AutoModel.from_config(config.text_config)
        self.post_init()

    @can_return_tuple
    def get_image_features(self, pixel_values, spatial_shapes, pixel_attention_mask, **kwargs):
        output = self.vision_tower(
            pixel_values=pixel_values,
            spatial_shapes=spatial_shapes,
            pixel_attention_mask=pixel_attention_mask,
            use_pooling_head=False,
            return_dict=True,
            **kwargs,
        )
        output.pooler_output = self.multi_modal_projector.project_grids(output.last_hidden_state, spatial_shapes)
        return output

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        pixel_values=None,
        spatial_shapes=None,
        pixel_attention_mask=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        image = (mm_encoder_outputs or {}).get("image")
        if pixel_values is not None:
            if image is not None:
                raise ValueError("Supply one image representation")
            image = self.get_image_features(pixel_values, spatial_shapes, pixel_attention_mask)
        return self.decode_images(
            input_ids,
            inputs_embeds,
            image,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            **kwargs,
        )


class Lfm2VlForConditionalGeneration(ImageTokenGeneration, Lfm2VlPreTrainedModel, GenerationMixin):
    decoder_type = Lfm2VlModel
    output_type = Lfm2VlCausalLMOutputWithPast

    def get_image_features(self, pixel_values, spatial_shapes, pixel_attention_mask, **kwargs):
        return self.model.get_image_features(pixel_values, spatial_shapes, pixel_attention_mask, **kwargs)

    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        spatial_shapes=None,
        pixel_attention_mask=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        return super().forward(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            spatial_shapes=spatial_shapes,
            pixel_attention_mask=pixel_attention_mask,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )


__all__ = ["Lfm2VlPreTrainedModel", "Lfm2VlModel", "Lfm2VlForConditionalGeneration"]
