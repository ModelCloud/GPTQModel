# SPDX-License-Identifier: Apache-2.0
"""Adept Fuyu projects flattened RGB patches directly into the Persimmon decoder."""
import torch
from torch import nn

from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..configuration import ModelingConfig
from ..native.llama.modeling_llama import LlamaModelBase
from ..persimmon import PersimmonConfig, PersimmonModel
from ..runtime import BaseModelOutputWithPooling, CausalLMOutputWithPast, GenerationMixin, can_return_tuple


class FuyuConfig(ModelingConfig):
    model_type = "fuyu"
    sub_configs = {"text_config": PersimmonConfig}

    def __init__(self, text_config=None, image_size=300, patch_size=30, num_channels=3,
                 image_token_id=71011, tie_word_embeddings=False, **kwargs):
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.image_token_id = image_token_id
        if not isinstance(text_config, PersimmonConfig):
            # Adept's original release keeps the decoder dimensions and RoPE base on the outer config.
            accepted = PersimmonConfig().to_dict().keys() | {"partial_rotary_factor", "rope_theta"}
            settings = {key: value for key, value in kwargs.items() if key in accepted}
            settings.update(text_config or {})
            settings.pop("model_type", None)
            self.text_config = PersimmonConfig(**settings)
        else:
            self.text_config = text_config
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)


class FuyuModel(LlamaModelBase):
    image_inputs = EncoderInputTraits("pixel_values")

    config_class = FuyuConfig
    no_split_modules = PersimmonModel.no_split_modules
    _can_record_outputs = PersimmonModel._can_record_outputs

    def __init__(self, config):
        super().__init__(config)
        self.language_model = PersimmonModel(config.text_config)
        self.vision_embed_tokens = nn.Linear(config.channels * config.patch_size**2,
                                             config.text_config.hidden_size)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.token_embedding

    def get_image_features(self, pixel_values, **kwargs):
        projected = self.vision_embed_tokens(pixel_values.to(self.vision_embed_tokens.weight))
        return BaseModelOutputWithPooling(last_hidden_state=projected)

    @can_return_tuple
    def forward(self, input_ids=None, inputs_embeds=None, pixel_values=None, image_patches=None,
                mm_encoder_outputs=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        pixels = pixel_values if image_patches is None else image_patches
        features = (mm_encoder_outputs or {}).get("image")
        if pixels is not None:
            if features is not None or (image_patches is not None and pixel_values is not None):
                raise ValueError("Supply a single source of image features")
            features = self.get_image_features(pixels)
        if features is not None:
            if input_ids is None:
                image_token = self.get_input_embeddings().weight[self.config.image_token_id]
                slots = (inputs_embeds == image_token).all(-1)
            else:
                slots = input_ids == self.config.image_token_id
            rows = features.last_hidden_state.reshape(-1, inputs_embeds.shape[-1]).to(inputs_embeds)
            torch._assert(slots.sum() == rows.shape[0], "Image patch and placeholder counts must match")
            inputs_embeds = inputs_embeds.masked_scatter(slots.unsqueeze(-1), rows)
        return self.language_model(inputs_embeds=inputs_embeds, **kwargs)


class FuyuForCausalLM(LlamaModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, mm_encoder_outputs=True)
    text_traits = PAGED_TEXT
    config_class = FuyuConfig
    no_split_modules = PersimmonModel.no_split_modules
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = FuyuModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    def prepare_inputs_for_generation(self, *args, is_first_iteration=False, **kwargs):
        inputs = super().prepare_inputs_for_generation(*args, is_first_iteration=is_first_iteration, **kwargs)
        if not is_first_iteration and inputs.get("cache") is not None:
            for key in ("pixel_values", "image_patches", "mm_encoder_outputs"):
                inputs.pop(key, None)
        return inputs

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, pixel_values=None, image_patches=None,
                mm_encoder_outputs=None, cache=None, labels=None, logits_to_keep=0, **kwargs):
        output = self.model(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds,
                            pixel_values=pixel_values, image_patches=image_patches, mm_encoder_outputs=mm_encoder_outputs,
                            cache=cache, **kwargs)
        indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(output.last_hidden_state[:, indices])
        loss = None if labels is None else self.loss_function(
            logits=logits, labels=labels, vocab_size=self.config.text_config.vocab, **kwargs
        )
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=output.cache,
                                      hidden_states=output.hidden_states, attentions=output.attentions)
