# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Condition native language towers on BLIP-2 learned image queries."""

from dataclasses import dataclass

import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.llama_layers import TwoProjectionMLP

from ..blip.modeling import BlipVisionModel
from ..model_entry import TypedModelBase
from ..native.opt.modeling_opt import OPTForCausalLM
from ..native.roberta.modeling_roberta import RobertaAttention, RobertaCrossAttention, RobertaSelfAttention
from ..runtime import (
    BaseModelOutputWithPooling,
    BaseModelOutputWithPoolingAndCrossAttentions,
    GenerationMixin,
    GradientCheckpointingLayer,
    ModelOutput,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_mask,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from ..t5.modeling import T5ForConditionalGeneration
from .configuration import Blip2Config, Blip2QFormerConfig, Blip2VisionConfig


class Blip2VisionModel(BlipVisionModel):
    config_class = Blip2VisionConfig


class Blip2QFormerLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_index):
        super().__init__()
        self.self_attn = RobertaAttention(config)
        self.cross_attn = None
        if layer_index % config.cross_attention_frequency == 0:
            self.cross_attn = RobertaAttention(config, is_cross_attention=True, source_width=config.encoder_hidden_size)
        self.mlp = TwoProjectionMLP(config.hidden_size, config.intermediate_size, bias=True, linear=nn.Linear)
        self.mlp.act_fn = ACT2FN[config.hidden_act]
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states, image_states, attention_mask=None, image_attention_mask=None, **kwargs):
        hidden_states = self.self_attn(hidden_states, attention_mask=attention_mask, **kwargs)
        return self._update_queries(hidden_states, image_states, image_attention_mask, **kwargs)

    def _update_queries(self, hidden_states, image_states, image_attention_mask, **kwargs):
        if self.cross_attn is not None:
            hidden_states = self.cross_attn(
                hidden_states, encoder_hidden_states=image_states, encoder_attention_mask=image_attention_mask,
                **kwargs,
            )
        return self.final_layernorm(hidden_states + self.dropout(self.mlp(hidden_states)))


class Blip2QFormerModel(TypedModelBase):
    config_class = Blip2QFormerConfig
    layer_class = Blip2QFormerLayer
    _supports_sdpa = True
    _can_record_outputs = {
        "hidden_states": Blip2QFormerLayer,
        "attentions": RobertaSelfAttention,
        "cross_attentions": RobertaCrossAttention,
    }

    def __init__(self, config, num_query_tokens):
        super().__init__(config)
        self.query_tokens = nn.Parameter(torch.zeros(1, num_query_tokens, config.hidden_size))
        self.layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.layers = nn.ModuleList(self.layer_class(config, index) for index in range(config.layers_hidden))
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if module is self:
            init.zeros_(self.query_tokens)

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, encoder_hidden_states, attention_mask=None, encoder_attention_mask=None, **kwargs):
        dtype = self.layernorm.weight.dtype
        queries = self.query_tokens.expand(encoder_hidden_states.shape[0], -1, -1)
        hidden_states = self.dropout(self.layernorm(queries.to(dtype=dtype)))
        return self._encode(hidden_states, encoder_hidden_states, attention_mask, encoder_attention_mask, **kwargs)

    def _encode(self, hidden_states, encoder_hidden_states, attention_mask, encoder_attention_mask, **kwargs):
        image_states = encoder_hidden_states.to(hidden_states)
        mask = create_bidirectional_mask(self.config, hidden_states, attention_mask)
        image_mask = create_bidirectional_mask(
            self.config, hidden_states, encoder_attention_mask, encoder_hidden_states=image_states,
        )
        for layer in self.layers:
            hidden_states = layer(hidden_states, image_states, mask, image_mask, **kwargs)
        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=hidden_states, pooler_output=hidden_states[:, 0],
        )


@dataclass
class Blip2ImageOutput(BaseModelOutputWithPooling):
    vision_outputs: BaseModelOutputWithPooling | None = None
    qformer_outputs: BaseModelOutputWithPoolingAndCrossAttentions | None = None


@dataclass
class Blip2CaptionOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    vision_outputs: BaseModelOutputWithPooling | None = None
    qformer_outputs: BaseModelOutputWithPoolingAndCrossAttentions | None = None
    language_model_outputs: ModelOutput | None = None


class Blip2ForConditionalGeneration(TypedModelBase, GenerationMixin):
    config_class = Blip2Config
    vision_class = Blip2VisionModel
    qformer_class = Blip2QFormerModel
    main_input_name = "pixel_values"
    input_modalities = ("image", "text")
    _supports_sdpa = True
    _keep_in_fp32_modules_strict = ["qformer"]
    _no_split_modules = ["BlipVisionLayer", "Blip2QFormerLayer", "OPTDecoderLayer", "T5Layer"]

    def __init__(self, config):
        super().__init__(config)
        self.vision_model = self.vision_class(config.vision_config)
        self.qformer = self.qformer_class(config.qformer_config, config.num_query_tokens)
        self.language_projection = nn.Linear(config.qformer_config.hidden_size, config.text_config.hidden_size)
        language_model = OPTForCausalLM if config.use_decoder_only_language_model else T5ForConditionalGeneration
        self.language_model = language_model(config.text_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.language_model.get_output_embeddings()

    def set_output_embeddings(self, value):
        self.language_model.set_output_embeddings(value)

    def get_encoder(self, modality=None):
        if modality is None and self.config.is_encoder_decoder:
            return self.language_model.get_encoder()
        return super().get_encoder(modality=modality)

    @can_return_tuple
    def get_image_features(self, pixel_values, interpolate_pos_encoding=False, *, query_options=None, **kwargs):
        vision = self.vision_model(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding, **kwargs)
        image_states = vision.last_hidden_state
        query_result = self.qformer(image_states, **(query_options or {}), **kwargs)
        queries = query_result.last_hidden_state[:, :self.config.num_query_tokens]
        projected = self.language_projection(queries.to(self.language_projection.weight.dtype))
        return Blip2ImageOutput(
            last_hidden_state=image_states, pooler_output=projected, hidden_states=vision.hidden_states,
            attentions=vision.attentions, vision_outputs=vision, qformer_outputs=query_result,
        )

    def _image_conditioned_inputs(self, image_features, input_ids, inputs_embeds, attention_mask, *, image_id):
        if input_ids is None and inputs_embeds is None:
            text = self.config.text_config
            bos = text.bos_token_id if text.bos_token_id is not None else text.eos_token_id
            tokens = [bos] if image_id is None else [image_id] * image_features.shape[1] + [bos]
            input_ids = torch.tensor(tokens, device=image_features.device).expand(image_features.shape[0], -1)
        embedding = self.get_input_embeddings()
        if inputs_embeds is None:
            inputs_embeds = embedding(input_ids.to(embedding.weight.device))
        if input_ids is not None:
            input_ids = input_ids.to(inputs_embeds.device)
        image_features = image_features.to(inputs_embeds)
        if image_features.shape[0] != inputs_embeds.shape[0]:
            raise ValueError("BLIP-2 requires one image per prompt")
        if attention_mask is None:
            attention_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=inputs_embeds.device)
        else:
            attention_mask = attention_mask.to(inputs_embeds.device)
        if attention_mask.shape != inputs_embeds.shape[:2]:
            raise ValueError("BLIP-2 attention mask must match the prompt shape")

        if image_id is None:
            # Older releases condition OPT on an embedding prefix and keep text IDs unchanged.
            prefix_mask = attention_mask.new_ones(image_features.shape[:2])
            return input_ids, torch.cat((image_features, inputs_embeds), dim=1), torch.cat(
                (prefix_mask, attention_mask), dim=1,
            )
        if input_ids is None:
            token = embedding.weight[image_id].to(inputs_embeds)
            image_slots = (inputs_embeds == token).all(dim=-1)
        else:
            image_slots = (input_ids == image_id).to(inputs_embeds.device)
        if (image_slots.sum(-1) != image_features.shape[1]).any() or (image_slots & ~attention_mask.bool()).any():
            raise ValueError("Each BLIP-2 image requires the configured number of visible image placeholders")
        return input_ids, inputs_embeds.masked_scatter(image_slots.unsqueeze(-1), image_features), attention_mask

    def _query_options(self, kwargs):
        return None

    def _visual_features(self, pixel_values, interpolate_pos_encoding, query_options, **kwargs):
        features = self.get_image_features(
            pixel_values, interpolate_pos_encoding=interpolate_pos_encoding, query_options=query_options, **kwargs,
        )
        return features, self.config.image_token_id

    def _position_ids(self, position_ids, mask):
        if position_ids is None:
            return None
        position_ids = position_ids.to(mask.device)
        if position_ids.shape[-1] == mask.shape[-1]:
            return position_ids
        prefix = self.config.num_query_tokens
        if self.config.image_token_id is not None or position_ids.shape[-1] != mask.shape[-1] - prefix:
            raise ValueError("BLIP-2 position IDs must cover the prompt or the complete legacy image and text prefix")
        image_positions = torch.arange(prefix, dtype=position_ids.dtype, device=mask.device)
        text_positions = torch.where(mask[:, prefix:].bool(), position_ids + prefix, -1)
        return torch.cat((image_positions.expand(mask.shape[0], -1), text_positions), dim=1)

    @can_return_tuple
    def forward(
        self, pixel_values, input_ids=None, attention_mask=None, inputs_embeds=None, labels=None,
        interpolate_pos_encoding=False, output_attentions=None, output_hidden_states=None, logits_to_keep=0,
        position_ids=None, **kwargs,
    ):
        image, image_id = self._visual_features(
            pixel_values, interpolate_pos_encoding, self._query_options(kwargs),
            output_attentions=output_attentions, output_hidden_states=output_hidden_states,
        )
        _, embeddings, mask = self._image_conditioned_inputs(
            image.pooler_output, input_ids, inputs_embeds, attention_mask, image_id=image_id,
        )
        if self.config.is_encoder_decoder:
            kwargs["labels"] = labels
        else:
            kwargs["position_ids"] = self._position_ids(position_ids, mask)
        text = self.language_model(
            inputs_embeds=embeddings, attention_mask=mask, output_attentions=output_attentions,
            output_hidden_states=output_hidden_states, logits_to_keep=logits_to_keep, **kwargs,
        )
        logits = text.logits
        loss = text.loss
        if labels is not None and self.config.use_decoder_only_language_model:
            logits = logits[:, -labels.shape[1]:].contiguous()
            loss = self.language_model.loss_function(logits, labels.to(logits.device), self.config.text_config.vocab)
        return Blip2CaptionOutput(
            loss=loss, logits=logits, vision_outputs=image.vision_outputs, qformer_outputs=image.qformer_outputs,
            language_model_outputs=text,
        )

    @torch.no_grad()
    def generate(
        self, pixel_values, input_ids=None, attention_mask=None, inputs_embeds=None, interpolate_pos_encoding=False,
        position_ids=None, **kwargs,
    ):
        image, image_id = self._visual_features(
            pixel_values, interpolate_pos_encoding, self._query_options(kwargs),
        )
        ids, embeddings, mask = self._image_conditioned_inputs(
            image.pooler_output, input_ids, inputs_embeds, attention_mask, image_id=image_id,
        )
        if kwargs.get("generation_config") is None:
            kwargs["generation_config"] = self.generation_config
        if self.config.is_encoder_decoder:
            return self.language_model.generate(inputs_embeds=embeddings, attention_mask=mask, **kwargs)
        if position_ids is not None:
            kwargs["position_ids"] = self._position_ids(position_ids, mask)
        if self.config.image_token_id is None:
            # The original release returns a BOS marker followed by the continuation.
            config = kwargs["generation_config"]
            for limit, default, offset in (("max_length", config.max_length, self.config.num_query_tokens - 1),
                                           ("min_length", config.min_length, self.config.num_query_tokens)):
                length = kwargs.get(limit, default)
                if length is not None:
                    kwargs[limit] = length + offset
            output = self.language_model.generate(inputs_embeds=embeddings, attention_mask=mask, **kwargs)
            sequences = output if torch.is_tensor(output) else output.sequences
            bos = sequences.new_full((sequences.shape[0], 1), self.config.text_config.bos_token_id)
            sequences = torch.cat((bos, sequences), dim=-1)
            if torch.is_tensor(output):
                return sequences
            output.sequences = sequences
            return output
        return self.language_model.generate(input_ids=ids, inputs_embeds=embeddings, attention_mask=mask, **kwargs)
