# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Kosmos-2 CLIP conditioning and a cache-capable, pre-norm text decoder."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT
from gptqmodel_torch.trocr_positions import TokenPositions

from ..model_entry import TypedModelBase
from ..native.bart.modeling_bart import BartAttn
from ..native.clip.modeling_clip import CLIPVisionModel
from ..runtime import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    CausalLMOutputWithPast,
    DynamicCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    OutputRecorder,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    merge_with_config_defaults,
    slice_logits_to_keep,
    torch_compilable_check,
)
from ..runtime import initialization as init
from .configuration import Kosmos2Config, Kosmos2TextConfig


class Kosmos2MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, inner = config.hidden_size, config.intermediate_size
        self.up = nn.Linear(width, inner)
        self.down = nn.Linear(inner, width)
        self.activation = ACT2FN[config.activation_function]
        self.activation_dropout = nn.Dropout(config.activation_dropout)
        self.activation_layernorm = nn.LayerNorm(inner, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden):
        hidden = self.activation_dropout(self.activation(self.up(hidden)))
        return self.dropout(self.down(self.activation_layernorm(hidden)))


class Kosmos2TextLayer(GradientCheckpointingLayer):
    attn_cls = BartAttn

    @staticmethod
    def context_layer_norm_eps(config):
        return config.layer_norm_eps

    def __init__(self, config, index):
        super().__init__()
        width, eps = config.hidden_size, config.layer_norm_eps
        self.input_layernorm = nn.LayerNorm(width, eps=eps)
        self.self_attn = self.attn_cls(
            width, config.attn_heads, config.attention_dropout, is_causal=True, is_decoder=True,
            config=config, layer_idx=index, context_layer_norm_eps=self.context_layer_norm_eps(config),
        )
        self.pre_mlp_layernorm = nn.LayerNorm(width, eps=eps)
        self.mlp = Kosmos2MLP(config)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden, attention_mask=None, cache=None, **kwargs):
        update, _ = self.self_attn(self.input_layernorm(hidden), attention_mask=attention_mask, cache=cache, **kwargs)
        hidden = hidden + self.dropout(update)
        return hidden + self.mlp(self.pre_mlp_layernorm(hidden))


class Kosmos2TextModel(TypedModelBase):
    config_class = Kosmos2TextConfig
    attn_features = SDPA
    layer_class = Kosmos2TextLayer
    _can_record_outputs = {
        "hidden_states": Kosmos2TextLayer,
        "attentions": OutputRecorder(BartAttn, index=1, layer_name="self_attn"),
    }

    def __init__(self, config):
        super().__init__(config)
        self._init_embeddings(config)
        self.layers = nn.ModuleList(self.layer_class(config, index) for index in range(config.layers_hidden))
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.embedding_scale = config.hidden_size**0.5 if config.scale_embedding else 1.0
        self.dropout = nn.Dropout(config.dropout)
        self.post_init()

    def _init_embeddings(self, config):
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, padding_idx=config.pad_token_id)
        self.position_embedding = TokenPositions(config.hidden_size, config.pad_token_id)

    def _embedding_output(self, hidden, positions, image_embeds_position_mask):
        return hidden * self.embedding_scale + positions.to(hidden)

    def _image_conditioning(self, hidden, image_embeds, image_embeds_position_mask):
        if image_embeds_position_mask is None or image_embeds_position_mask.ndim != 2:
            raise ValueError("Kosmos-2 requires a two-dimensional image slot mask with image embeddings")
        batch, seq, width = hidden.shape
        if image_embeds.ndim != 3 or image_embeds.shape[0] != batch or image_embeds.shape[-1] != width:
            raise ValueError("Kosmos-2 image embeddings must match the decoder batch and embedding width")
        if image_embeds_position_mask.shape[0] != batch or image_embeds_position_mask.shape[-1] > seq:
            raise ValueError("Kosmos-2 image slots must fit in the decoder prompt")
        slots = image_embeds_position_mask.to(device=hidden.device, dtype=torch.bool)
        slots = F.pad(slots, (0, seq - slots.shape[-1]))
        torch_compilable_check(
            (slots.sum(-1) == image_embeds.shape[1]).all(),
            "Each Kosmos-2 prompt needs one image slot per projected image embedding",
            ValueError,
        )
        return hidden.masked_scatter(slots.unsqueeze(-1), image_embeds.to(hidden))

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, image_embeds=None, image_embeds_position_mask=None,
                cache=None, inputs_embeds=None, position_ids=None, use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids or inputs_embeds for Kosmos-2")
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        seen = cache.get_seq_length() if cache is not None else 0
        hidden = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if image_embeds is not None:
            hidden = self._image_conditioning(hidden, image_embeds, image_embeds_position_mask)
        if position_ids is not None:
            positions = self.position_embedding._encode(position_ids)
        elif input_ids is not None:
            positions = self.position_embedding(input_ids, seen)
        else:
            positions = self.position_embedding.from_embeddings(hidden, seen)
        hidden = self.dropout(self._embedding_output(hidden, positions, image_embeds_position_mask))
        mask = create_causal_mask(self.config, hidden, attention_mask, cache)
        for layer in self.layers:
            if self.training and self.config.layerdrop and torch.rand((), device=hidden.device) < self.config.layerdrop:
                continue
            hidden = layer(hidden, attention_mask=mask, cache=cache, **kwargs)
        return BaseModelOutputWithPast(last_hidden_state=self.final_layernorm(hidden), cache=cache)


class Kosmos2ImageProjection(nn.Module):
    attn_cls = BartAttn

    def __init__(self, config):
        super().__init__()
        text, vision = config.text_config, config.vision_config
        width = text.hidden_size
        self.input_projection = nn.Linear(vision.hidden_size, width)
        self.query_embeddings = nn.Parameter(torch.empty(config.latent_query_num, width))
        self.cross_attn = self.attn_cls(width, text.attn_heads, text.attention_dropout, config=text)

    def forward(self, features):
        projected = self.input_projection(features)
        queries = self.query_embeddings.expand(projected.shape[0], -1, -1)
        memory = torch.cat((projected, queries), dim=1)
        return self.cross_attn(queries, key_value_states=memory)


@dataclass
class Kosmos2CausalLMOutput(CausalLMOutputWithPast):
    image_outputs: BaseModelOutputWithPooling | None = None

    @property
    def image_embeds(self):
        return None if self.image_outputs is None else self.image_outputs.pooler_output


class Kosmos2ForConditionalGeneration(TypedModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("interpolate_pos_encoding",))

    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = Kosmos2Config
    input_modalities = ("image", "text")
    attn_features = SDPA
    supports_gradient_checkpointing = True
    no_split_modules = ["CLIPEncoderLayer", "Kosmos2TextLayer"]
    _tied_weights_keys = {"lm_head.weight": "text_model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        config.vision_config.resolved_attn = config.resolved_attn
        config.text_config.resolved_attn = config.resolved_attn
        self.vision_model = CLIPVisionModel(config.vision_config)
        self.image_to_text_projection = Kosmos2ImageProjection(config)
        self.text_model = Kosmos2TextModel(config.text_config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Kosmos2ImageProjection):
            init.normal_(module.query_embeddings, std=self.config.text_config.init_std)

    def get_input_embeddings(self):
        return self.text_model.token_embedding

    def set_input_embeddings(self, embeddings):
        self.text_model.token_embedding = embeddings

    def get_image_features(self, pixel_values, interpolate_pos_encoding=False, **kwargs):
        output = self.vision_model(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding, **kwargs)
        features = F.normalize(self.vision_model.final_layernorm(output.last_hidden_state), dim=-1)
        output.pooler_output, _ = self.image_to_text_projection(features)
        return output

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_ids=None, pixel_values=None, attention_mask=None, image_embeds_position_mask=None,
                cache=None, image_embeds=None, inputs_embeds=None, position_ids=None, labels=None,
                use_cache=None, logits_to_keep=0, interpolate_pos_encoding=False, **kwargs):
        image_outputs = None
        if pixel_values is not None:
            if image_embeds is not None:
                raise ValueError("Supply image pixels or precomputed Kosmos-2 embeddings")
            image_outputs = self.get_image_features(pixel_values, interpolate_pos_encoding, **kwargs)
            image_embeds = image_outputs.pooler_output
        output = self.text_model(
            input_ids=input_ids, attention_mask=attention_mask, cache=cache, image_embeds=image_embeds,
            image_embeds_position_mask=image_embeds_position_mask, inputs_embeds=inputs_embeds,
            position_ids=position_ids, use_cache=use_cache, **kwargs,
        )
        hidden = slice_logits_to_keep(output.last_hidden_state, logits_to_keep if labels is None else 0)
        logits = self.lm_head(hidden)
        loss = None if labels is None else self.loss_function(logits, labels, self.config.text_config.vocab, **kwargs)
        return Kosmos2CausalLMOutput(
            loss=loss, logits=logits, cache=output.cache, hidden_states=output.hidden_states,
            attentions=output.attentions, image_outputs=image_outputs,
        )

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        # Fairseq positions use the prompt's padding and the physical cache length.
        return None

    def prepare_inputs_for_generation(self, input_ids, next_sequence_length=None, cache=None, attention_mask=None,
                                      inputs_embeds=None, is_first_iteration=False, **kwargs):
        inputs = super().prepare_inputs_for_generation(
            input_ids, next_sequence_length=next_sequence_length, cache=cache, attention_mask=attention_mask,
            inputs_embeds=inputs_embeds, is_first_iteration=is_first_iteration, **kwargs,
        )
        if not is_first_iteration and kwargs.get("use_cache", True):
            inputs.pop("image_embeds", None)
            inputs.pop("image_embeds_position_mask", None)
        return inputs

    @torch.no_grad()
    def generate(self, inputs=None, *, pixel_values=None, image_embeds=None, interpolate_pos_encoding=False, **kwargs):
        if pixel_values is not None:
            if image_embeds is not None:
                raise ValueError("Supply image pixels or precomputed Kosmos-2 embeddings")
            image_embeds = self.get_image_features(pixel_values, interpolate_pos_encoding).pooler_output
        return super().generate(inputs, image_embeds=image_embeds, **kwargs)
