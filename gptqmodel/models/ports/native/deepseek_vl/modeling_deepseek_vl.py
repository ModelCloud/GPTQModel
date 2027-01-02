# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD, CompileTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    GenerationMixin,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    can_return_tuple,
    slice_logits_to_keep,
)
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModel, NativeModelBase
from .configuration_deepseek_vl import DeepseekVLConfig


class DeepseekVLBaseModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    pass


class DeepseekVLCausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    pass


class DeepseekVLAligner(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.text_config.hidden_size
        self.linear1 = nn.Linear(config.vision_config.hidden_size, width)
        self.activation = nn.GELU()
        self.linear2 = nn.Linear(width, width)

    def forward(self, patches):
        return self.linear2(self.activation(self.linear1(patches)))


class DeepseekVLModelBase(NativeModelBase):
    config_class = DeepseekVLConfig
    base_model_prefix = "model"
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    attn_features = SDPA | FLASH
    compile_traits = CompileTraits(fullgraph=True)


class ImageTokenDecoder:
    @can_return_tuple
    def forward(
        self, input_ids=None, pixel_values=None, attention_mask=None, position_ids=None,
        cache=None, inputs_embeds=None, use_cache=None, mm_encoder_outputs=None, **kwargs,
    ):
        image = (mm_encoder_outputs or {}).get("image")
        if pixel_values is not None:
            if image is not None:
                raise ValueError("Supply one image representation")
            image = self.get_image_features(pixel_values)
        return self.decode_images(input_ids, inputs_embeds, image, attention_mask=attention_mask,
                                  position_ids=position_ids, cache=cache, use_cache=use_cache, **kwargs)

    def get_placeholder_mask(self, input_ids, inputs_embeds, image_features):
        token = self.config.image_token_id
        if input_ids is None:
            special = self.get_input_embeddings().weight[token]
            mask = (inputs_embeds == special).all(dim=-1)
        else:
            mask = input_ids == token
        if mask.sum() * inputs_embeds.size(-1) != image_features.numel():
            raise ValueError("Image feature count does not match the number of image tokens")
        return mask.unsqueeze(-1)

    def decode_images(self, input_ids, inputs_embeds, image, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.language_model.get_input_embeddings()(input_ids)
        if image is not None:
            features = image.pooler_output
            if isinstance(features, (tuple, list)):
                features = torch.cat(features)
            mask = self.get_placeholder_mask(input_ids, inputs_embeds, features)
            inputs_embeds = inputs_embeds.masked_scatter(mask, features.to(inputs_embeds))
        result = self.language_model(inputs_embeds=inputs_embeds, return_dict=True, **kwargs)
        return self.output_type(**result, image_outputs=image)


class DeepseekVLModel(ImageTokenDecoder, DeepseekVLModelBase):
    image_inputs = EncoderInputTraits("pixel_values")

    output_type = DeepseekVLBaseModelOutputWithPast

    def __init__(self, config):
        super().__init__(config)
        self.vision_model = NativeModel.build(config.vision_config)
        self.aligner = DeepseekVLAligner(config)
        self.language_model = NativeModel.build(config.text_config)
        self.post_init()

    @can_return_tuple
    def get_image_features(self, pixel_values, **kwargs):
        output = self.vision_model(pixel_values, return_dict=True, **kwargs)
        output.pooler_output = self.aligner(output.last_hidden_state)
        return output



class ImageTokenGeneration:
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head(pipeline=False, fsdp=False)
    output_modalities = ("text",)

    def __init__(self, config):
        config = self._normalize_constructor_config(config)
        super().__init__(config)
        self.model = self.decoder_type(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    @can_return_tuple
    def forward(
        self, input_ids=None, pixel_values=None, attention_mask=None, position_ids=None, cache=None,
        inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, mm_encoder_outputs=None, **kwargs,
    ):
        result = self.model(input_ids=input_ids, pixel_values=pixel_values, attention_mask=attention_mask,
                            position_ids=position_ids, cache=cache, inputs_embeds=inputs_embeds,
                            use_cache=use_cache, mm_encoder_outputs=mm_encoder_outputs, return_dict=True, **kwargs)
        logits = self.lm_head(slice_logits_to_keep(result.last_hidden_state, logits_to_keep))
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs)
        return self.output_type(loss=loss, logits=logits, cache=result.cache, hidden_states=result.hidden_states,
                                attentions=result.attentions, image_outputs=result.image_outputs)


class DeepseekVLForConditionalGeneration(ImageTokenGeneration, DeepseekVLModelBase, GenerationMixin):
    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    decoder_type = DeepseekVLModel
    output_type = DeepseekVLCausalLMOutputWithPast
