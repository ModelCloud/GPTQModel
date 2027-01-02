# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.lfm2_vl import Lfm2VlMultiModalProjector
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    GenerationMixin,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    can_return_tuple,
)
from ..auto import NativeModel, NativeModelBase
from ..deepseek_vl.modeling_deepseek_vl import ImageTokenDecoder, ImageTokenGeneration
from .configuration_lfm2_vl import Lfm2VlConfig


class Lfm2VlModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    pass


class Lfm2VlCausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    pass


class Lfm2VlModelBase(NativeModelBase):
    config_class = Lfm2VlConfig
    base_model_prefix = "model"
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    attn_features = SDPA_FLEX | FLASH


class Lfm2VlModel(ImageTokenDecoder, Lfm2VlModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("spatial_shapes", "pixel_attention_mask"))

    output_type = Lfm2VlModelOutputWithPast

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = NativeModel.build(config.vision_config)
        self.multi_modal_projector = Lfm2VlMultiModalProjector(config)
        self.language_model = NativeModel.build(config.text_config)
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


class Lfm2VlForConditionalGeneration(ImageTokenGeneration, Lfm2VlModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("spatial_shapes", "pixel_attention_mask"))

    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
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


__all__ = ["Lfm2VlModelBase", "Lfm2VlModel", "Lfm2VlForConditionalGeneration"]
