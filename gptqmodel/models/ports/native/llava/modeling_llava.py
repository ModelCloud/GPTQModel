# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD, CompileTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    GenerationMixin,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    can_return_tuple,
)
from ..auto import NativeModel, NativeModelBase
from ..deepseek_vl.modeling_deepseek_vl import ImageTokenDecoder, ImageTokenGeneration
from .configuration_llava import LlavaConfig


class LlavaModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    pass


class LlavaCausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    pass


class LlavaMultiModalProjector(nn.Module):
    def __init__(self, config):
        super().__init__()
        layers = config.vision_feature_layer
        inputs = config.vision_config.hidden_size * (len(layers) if isinstance(layers, list) else 1)
        width = config.text_config.hidden_size
        self.linear_1 = nn.Linear(inputs, width, bias=config.multimodal_projector_bias)
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(width, width, bias=config.multimodal_projector_bias)

    def forward(self, features):
        return self.linear_2(self.act(self.linear_1(features)))


class LlavaModelBase(NativeModelBase):
    config_class = LlavaConfig
    base_model_prefix = "model"
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    attn_features = SDPA | FLASH
    compile_traits = CompileTraits(fullgraph=True)


class LlavaModel(ImageTokenDecoder, LlavaModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("vision_feature_layer", "vision_feature_select_strategy", "image_sizes"))

    output_type = LlavaModelOutputWithPast
    projector_class = LlavaMultiModalProjector

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = NativeModel.build(config.vision_config)
        self.multi_modal_projector = self.projector_class(config)
        self.language_model = NativeModel.build(config.text_config)
        self.post_init()

    def _select_vision_features(self, pixel_values, vision_feature_layer, vision_feature_select_strategy, *, tower=None, **kwargs):
        layers = self.config.vision_feature_layer if vision_feature_layer is None else vision_feature_layer
        strategy = vision_feature_select_strategy or self.config.vision_feature_select_strategy
        kwargs["output_hidden_states"] = kwargs.get("output_hidden_states") or layers
        tower = self.vision_tower if tower is None else tower
        output = tower(pixel_values, return_dict=True, **kwargs)
        selected = [output.hidden_states[i] for i in (layers if isinstance(layers, list) else [layers])]
        features = torch.cat(selected, dim=-1) if len(selected) > 1 else selected[0]
        if strategy == "default":
            features = features[:, 1:]
        elif strategy != "full":
            raise ValueError(f"Unknown vision feature selection strategy {strategy}")
        return output, features

    @can_return_tuple
    def get_image_features(self, pixel_values, vision_feature_layer=None, vision_feature_select_strategy=None,
                           image_sizes=None, **kwargs):
        if image_sizes is not None:
            kwargs["image_sizes"] = image_sizes
        output, features = self._select_vision_features(
            pixel_values, vision_feature_layer, vision_feature_select_strategy, **kwargs
        )
        projected = self.multi_modal_projector(features)
        if image_sizes is None:
            output.pooler_output = list(projected)
        else:
            sizes = torch.as_tensor(image_sizes) // self.config.vision_config.patch_size
            output.pooler_output = list(projected.squeeze(0).split(sizes.prod(-1).tolist()))
        return output

    @can_return_tuple
    def forward(
        self, input_ids=None, pixel_values=None, attention_mask=None, position_ids=None, cache=None,
        inputs_embeds=None, vision_feature_layer=None, vision_feature_select_strategy=None, image_sizes=None,
        mm_encoder_outputs=None, **kwargs,
    ):
        image = (mm_encoder_outputs or {}).get("image")
        if pixel_values is not None:
            if image is not None:
                raise ValueError("Supply one image representation")
            image = self.get_image_features(pixel_values, vision_feature_layer, vision_feature_select_strategy,
                                            image_sizes, **kwargs)
        return self.decode_images(input_ids, inputs_embeds, image, attention_mask=attention_mask,
                                  position_ids=position_ids, cache=cache, **kwargs)


class LlavaForConditionalGeneration(ImageTokenGeneration, LlavaModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("vision_feature_layer", "vision_feature_select_strategy"))

    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    decoder_type = LlavaModel
    output_type = LlavaCausalLMOutputWithPast

    def get_image_features(self, pixel_values, vision_feature_layer=None, vision_feature_select_strategy=None, **kwargs):
        return self.model.get_image_features(pixel_values, vision_feature_layer, vision_feature_select_strategy, **kwargs)

    def forward(
        self, input_ids=None, pixel_values=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
        vision_feature_layer=None, vision_feature_select_strategy=None, image_sizes=None, labels=None, use_cache=None, logits_to_keep=0, mm_encoder_outputs=None, **kwargs,
    ):
        return super().forward(
            input_ids=input_ids, pixel_values=pixel_values, attention_mask=attention_mask, position_ids=position_ids,
            cache=cache, inputs_embeds=inputs_embeds, vision_feature_layer=vision_feature_layer, vision_feature_select_strategy=vision_feature_select_strategy, image_sizes=image_sizes,
            labels=labels, use_cache=use_cache, logits_to_keep=logits_to_keep, mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
