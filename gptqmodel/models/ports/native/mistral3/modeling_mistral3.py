# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compose a vision tower and causal decoder for Mistral 3 multimodal checkpoints."""

from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD, CompileTraits
from gptqmodel_torch.pixtral_layers import Mistral3MultiModalProjector, Mistral3PatchMerger  # noqa: F401
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    GenerationMixin,
    MultimodalMoeBaseModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
    can_return_tuple,
    slice_logits_to_keep,
    torch_compilable_check,
)
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModel, NativeModelBase
from ..mistral.modeling_mistral import MistralRMSNorm
from .configuration_mistral3 import Mistral3Config


class Mistral3RMSNorm(MistralRMSNorm):
    pass


class _ImageFeatures:
    @property
    def image_hidden_states(self):
        return self.image_outputs.pooler_output if self.image_outputs is not None else None


@dataclass
class Mistral3CausalLMOutputWithPast(_ImageFeatures, MultimodalMoeCausalLMOutputWithPast):
    pass


@dataclass
class Mistral3ModelOutputWithPast(_ImageFeatures, MultimodalMoeBaseModelOutputWithPast):
    pass


class Mistral3ModelBase(NativeModelBase):
    config_class = Mistral3Config
    base_model_prefix = "model"
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)


class Mistral3Model(Mistral3ModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("image_sizes", "vision_feature_layer"))

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = NativeModel.build(config.vision_config)
        self.multi_modal_projector = Mistral3MultiModalProjector(config)
        self.language_model = NativeModel.build(config.text_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def _vision_features_for_projection(self, pixel_values, image_sizes, vision_feature_layer, **kwargs):
        layers = self.config.vision_feature_layer if vision_feature_layer is None else vision_feature_layer
        if not kwargs.get("output_hidden_states"):
            kwargs["output_hidden_states"] = layers
        output = self.vision_tower(pixel_values, image_sizes=image_sizes, return_dict=True, **kwargs)
        selected = (output.hidden_states[layers] if isinstance(layers, int)
                    else torch.cat([output.hidden_states[i] for i in layers], dim=-1))
        return output, selected

    @can_return_tuple
    def get_image_features(self, pixel_values, image_sizes, vision_feature_layer=None, **kwargs):
        output, selected = self._vision_features_for_projection(pixel_values, image_sizes, vision_feature_layer, **kwargs)
        features = self.multi_modal_projector(selected.squeeze(0), image_sizes)
        stride = self.config.vision_config.patch_size * self.config.spatial_merge_size
        counts = (torch.as_tensor(image_sizes) // stride).prod(dim=-1).tolist()
        output.pooler_output = features.split(counts)
        return output

    def get_placeholder_mask(self, input_ids, inputs_embeds, image_features):
        if input_ids is None:
            marker = self.get_input_embeddings().weight[self.config.image_token_id]
            mask = (inputs_embeds == marker).all(dim=-1)
        else:
            mask = input_ids == self.config.image_token_id
        torch_compilable_check(mask.sum() * inputs_embeds.shape[-1] == image_features.numel(),
                               "Image placeholder count must match the projected patch count")
        return mask.unsqueeze(-1)

    @can_return_tuple
    def forward(self, input_ids=None, pixel_values=None, attention_mask=None, position_ids=None,
                cache=None, inputs_embeds=None, vision_feature_layer=None, use_cache=None, image_sizes=None,
                mm_encoder_outputs=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        image = (mm_encoder_outputs or {}).get("image")
        if image is None and pixel_values is not None:
            image = self.get_image_features(pixel_values, image_sizes, vision_feature_layer)
        if image is not None:
            projected = torch.cat(image.pooler_output).to(inputs_embeds)
            mask = self.get_placeholder_mask(input_ids, inputs_embeds, projected)
            inputs_embeds = inputs_embeds.masked_scatter(mask, projected)
        text = self.language_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                                   position_ids=position_ids, cache=cache, use_cache=use_cache, **kwargs)
        return Mistral3ModelOutputWithPast(**text, image_outputs=image)


class Mistral3ForConditionalGeneration(Mistral3ModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("image_sizes", "vision_feature_layer"))

    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head(pipeline=False, fsdp=False)
    backbone_class = Mistral3Model

    def __init__(self, config):
        super().__init__(config)
        self.model = self.backbone_class(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    def get_output_embeddings(self):
        return self.lm_head

    def get_image_features(self, pixel_values, image_sizes, vision_feature_layer=None, **kwargs):
        return self.model.get_image_features(pixel_values, image_sizes, vision_feature_layer, **kwargs)

    @can_return_tuple
    def forward(self, input_ids=None, pixel_values=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, image_sizes=None,
                mm_encoder_outputs=None, **kwargs):
        output = self.model(input_ids=input_ids, pixel_values=pixel_values, attention_mask=attention_mask,
                            position_ids=position_ids, cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache,
                            image_sizes=image_sizes, mm_encoder_outputs=mm_encoder_outputs, **kwargs)
        logits = self.lm_head(slice_logits_to_keep(output.last_hidden_state, logits_to_keep))
        loss = None if labels is None else self.loss_function(logits=logits, labels=labels,
                                                             vocab_size=self.config.text_config.vocab, **kwargs)
        return Mistral3CausalLMOutputWithPast(loss=loss, logits=logits, cache=output.cache,
                                              hidden_states=output.hidden_states, attentions=output.attentions,
                                              router_logits=output.router_logits, image_outputs=output.image_outputs)
