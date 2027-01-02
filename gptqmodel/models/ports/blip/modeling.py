# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native BLIP captioning and image-text retrieval."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import EAGER
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import eager_attn as eager_attn_forward
from gptqmodel_torch.bert_layers import BertPredictionTransform
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, ForwardTraits, Objective
from gptqmodel_torch.llama_layers import TwoProjectionMLP
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.clip.modeling_clip import (
    CLIPEncoder,
    CLIPEncoderLayer,
    CLIPOutput,
    CLIPTextEmbeddings,
    image_text_contrastive_loss,
)
from ..native.roberta.modeling_roberta import RobertaAttn, RobertaCrossAttn, RobertaPooler, RobertaSelfAttn
from ..runtime import (
    BaseModelOutputWithPooling,
    CausalLMOutputWithCrossAttentions,
    DynamicCache,
    EncoderDecoderCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    ModelOutput,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_padding_mask,
    create_causal_mask,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..runtime import initialization as init
from .configuration import BlipConfig, BlipTextConfig, BlipVisionConfig


class BlipVisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_size = config.patch_size
        self.grid_size = config.image_size // config.patch_size
        self.patch_embedding = nn.Conv2d(
            config.channels, config.hidden_size, self.patch_size, stride=self.patch_size,
        )
        self.class_embedding = nn.Parameter(torch.empty(1, 1, config.hidden_size))
        self.position_embedding = nn.Parameter(torch.empty(1, self.grid_size**2 + 1, config.hidden_size))

    def forward(self, pixel_values, interpolate_pos_encoding=False):
        patches = self.patch_embedding(pixel_values.to(dtype=self.patch_embedding.weight.dtype))
        grid = patches.shape[-2:]
        tokens = torch.cat((self.class_embedding.expand(patches.shape[0], -1, -1),
                            patches.flatten(2).transpose(1, 2)), dim=1)
        positions = self.position_embedding
        if interpolate_pos_encoding and grid != (self.grid_size, self.grid_size):
            grid_positions = positions[:, 1:].transpose(1, 2).unflatten(-1, (self.grid_size, self.grid_size))
            resized = F.interpolate(grid_positions, size=grid, mode="bicubic", align_corners=False)
            positions = torch.cat((positions[:, :1], resized.flatten(2).transpose(1, 2)), dim=1)
        return tokens + positions[:, :tokens.size(1)]


class BlipVisionAttn(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.attn_heads = config.attn_heads
        self.head_dim = config.hidden_size // self.attn_heads
        self.scaling = self.head_dim**-0.5
        self.is_causal = False
        self.dropout = config.attention_dropout
        self.fused_qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.qkv_bias)
        self.out = nn.Linear(config.hidden_size, config.hidden_size)

    def forward(self, hidden_states, attention_mask=None, **kwargs):
        q, k, v = self.fused_qkv(hidden_states).unflatten(-1, (3, self.attn_heads, self.head_dim)).permute(2, 0, 3, 1, 4)
        attend = self.config.attention_plan.kernel or eager_attn_forward
        context, weights = attend(
            self, q, k, v, attention_mask, scaling=self.scaling, dropout=self.dropout if self.training else 0.0,
            **kwargs,
        )
        return self.out(context.reshape_as(hidden_states)), weights


class BlipVisionLayer(CLIPEncoderLayer):
    attn_class = BlipVisionAttn


class BlipVisionEncoder(CLIPEncoder):
    layer_class = BlipVisionLayer


class BlipVisionModel(TypedModelBase):
    config_class = BlipVisionConfig
    main_input_name = "pixel_values"
    attn_features = EAGER
    _can_record_outputs = {"hidden_states": BlipVisionLayer, "attentions": BlipVisionAttn}

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = BlipVisionEmbeddings(config)
        self.encoder = BlipVisionEncoder(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, BlipVisionEmbeddings):
            init.normal_(module.class_embedding, std=self.config.initializer_range)
            init.normal_(module.position_embedding, std=self.config.initializer_range)

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, interpolate_pos_encoding=False, **kwargs):
        kwargs["is_causal"] = False
        patches = self.embeddings(pixel_values, interpolate_pos_encoding)
        hidden_states = self.final_layernorm(self.encoder(patches, **kwargs).last_hidden_state)
        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states, pooler_output=self.final_layernorm(hidden_states[:, 0]),
        )


class BlipTextEmbeddings(CLIPTextEmbeddings):
    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, padding_idx=config.pad_token_id)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, input_ids=None, position_ids=None, inputs_embeds=None):
        return self.dropout(self.LayerNorm(super().forward(input_ids, position_ids, inputs_embeds)))


class BlipMultimodalLayer(GradientCheckpointingLayer):
    """Attention and feed-forward weights shared by caption and query blocks."""

    def __init__(self, config, *, is_causal, cross_attention, layer_idx=None):
        super().__init__()
        self.self_attn = RobertaAttn(config, is_causal=is_causal, layer_idx=layer_idx)
        self.cross_attn = None
        if cross_attention:
            self.cross_attn = RobertaAttn(
                config, layer_idx=layer_idx, is_cross_attention=True, source_width=config.encoder_hidden_size,
            )
        self.mlp = TwoProjectionMLP(config.hidden_size, config.intermediate_size, bias=True, linear=nn.Linear)
        self.mlp.act_fn = ACT2FN[config.hidden_act]
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def _update_queries(self, hidden_states, image_states, image_attention_mask, **kwargs):
        if self.cross_attn is not None and image_states is not None:
            # Text decoder causality does not apply to image keys.
            kwargs["is_causal"] = False
            hidden_states = self.cross_attn(
                hidden_states, encoder_hidden_states=image_states, encoder_attention_mask=image_attention_mask, **kwargs,
            )
        return self.final_layernorm(hidden_states + self.dropout(self.mlp(hidden_states)))


class BlipTextLayer(BlipMultimodalLayer):
    def __init__(self, config, layer_idx, *, is_causal=True):
        super().__init__(config, is_causal=is_causal, cross_attention=True, layer_idx=layer_idx)

    def forward(
        self, hidden_states, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
        cache=None, **kwargs,
    ):
        hidden_states = self.self_attn(hidden_states, attention_mask=attention_mask, cache=cache, **kwargs)
        return self._update_queries(hidden_states, encoder_hidden_states, encoder_attention_mask, cache=cache, **kwargs)


class BlipTextDecoder(TypedModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    config_class = BlipTextConfig
    attn_features = EAGER
    _tied_weights_keys = {"lm_head.weight": "embeddings.token_embedding.weight"}
    _can_record_outputs = {
        "hidden_states": BlipTextLayer,
        "attentions": RobertaSelfAttn,
        "cross_attentions": RobertaCrossAttn,
    }

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = BlipTextEmbeddings(config)
        self.layers = nn.ModuleList(BlipTextLayer(config, index) for index in range(config.layers_hidden))
        self.prediction_transform = BertPredictionTransform(
            config.hidden_size, config.hidden_size, config.layer_norm_eps, ACT2FN[config.hidden_act],
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.token_embedding

    def set_input_embeddings(self, value):
        self.embeddings.token_embedding = value

    def _prepare_cache_for_generation(self, generation_config, model_kwargs, generation_mode, batch_size, max_cache_length):
        super()._prepare_cache_for_generation(
            generation_config, model_kwargs, generation_mode, batch_size, max_cache_length,
        )
        cache = model_kwargs.get("cache")
        if cache is not None and model_kwargs.get("encoder_hidden_states") is not None:
            if not isinstance(cache, EncoderDecoderCache):
                model_kwargs["cache"] = EncoderDecoderCache(cache, DynamicCache(config=self.config))

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None,
        encoder_hidden_states=None, encoder_attention_mask=None, labels=None, cache=None,
        use_cache=None, logits_to_keep=0, shift_labels=None, reduction="mean", **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply one BLIP text representation")
        if labels is not None:
            use_cache = False
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if cache is not None and encoder_hidden_states is not None and not isinstance(cache, EncoderDecoderCache):
            cache = EncoderDecoderCache(cache, DynamicCache(config=self.config))
        start = cache.get_seq_length() if cache is not None else 0
        text = input_ids if input_ids is not None else inputs_embeds
        if position_ids is None:
            position_ids = torch.arange(start, start + text.shape[1], device=text.device)[None]
        hidden_states = self.embeddings(input_ids, position_ids, inputs_embeds)
        mask = create_causal_mask(self.config, hidden_states, attention_mask, cache, position_ids)
        if encoder_attention_mask is not None:
            encoder_attention_mask = create_bidirectional_padding_mask(
                self.config, hidden_states, encoder_attention_mask, encoder_hidden_states=encoder_hidden_states,
            )
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, attention_mask=mask, encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask, cache=cache, **kwargs,
            )
        selected = slice_logits_to_keep(hidden_states, logits_to_keep)
        logits = self.lm_head(self.prediction_transform(selected))
        loss = None
        if labels is not None:
            # A caller can align targets before sharding or selecting positions.
            if shift_labels is None:
                scores, targets = logits[:, :-1], labels[:, 1:]
            else:
                scores, targets = logits, shift_labels
            loss = F.cross_entropy(
                scores.reshape(-1, self.config.vocab), targets.reshape(-1).to(logits.device),
                reduction=reduction, label_smoothing=self.config.label_smoothing,
            )
            if reduction == "none":
                loss = loss.view(logits.size(0), -1).sum(1)
        return CausalLMOutputWithCrossAttentions(loss=loss, logits=logits, cache=cache)


@dataclass
class BlipCaptionOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    image_embeds: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None
    hidden_states: tuple[torch.Tensor, ...] | None = None
    attentions: tuple[torch.Tensor, ...] | None = None


class BlipForConditionalGeneration(TypedModelBase, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    config_class = BlipConfig
    main_input_name = "pixel_values"
    supports_gradient_checkpointing = True
    attn_features = EAGER
    no_split_modules = ["BlipVisionLayer", "BlipTextLayer"]
    question_encoder_class = None
    _tied_weights_keys = {"text_decoder.lm_head.weight": "text_decoder.embeddings.token_embedding.weight"}
    _keys_to_ignore_on_load_unexpected = [
        r"^text_decoder\.bert\.embeddings\.position_ids$",
        r"^text_decoder\.cls\.predictions\.decoder\.bias$",
    ]

    def __init__(self, config):
        super().__init__(config)
        self.vision_model = BlipVisionModel(config.vision_config)
        self.text_decoder = BlipTextDecoder(config.text_config)
        if self.question_encoder_class is not None:
            self.text_encoder = self.question_encoder_class(config.text_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.text_decoder.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.text_decoder.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.text_decoder.lm_head

    def set_output_embeddings(self, value):
        self.text_decoder.lm_head = value

    def _caption_prefix(self, input_ids, attention_mask, device, batch_size):
        config = self.config.text_config
        if input_ids is None:
            return torch.full((batch_size, 1), config.bos_token_id, dtype=torch.long, device=device), None
        input_ids = torch.as_tensor(input_ids, device=device)
        if input_ids.ndim != 2 or input_ids.shape[0] != batch_size or input_ids.shape[1] < 2:
            raise ValueError("BLIP caption prefixes need one tokenized prompt with special tokens per image")
        if attention_mask is None:
            prompt = input_ids[:, :-1].clone()
            prompt[:, 0] = config.bos_token_id
            return prompt, None

        # Generation consumes left-padded prefixes. Remove the terminal token
        # from each row before aligning the remaining tokens at the right.
        attention_mask = attention_mask.to(device=device, dtype=torch.bool)
        if attention_mask.shape != input_ids.shape or (attention_mask.sum(-1) < 2).any():
            raise ValueError("Each BLIP caption prefix needs at least two unmasked tokens")
        columns = torch.arange(input_ids.shape[1], device=device)
        last = torch.where(attention_mask, columns, -1).amax(dim=-1, keepdim=True)
        gather = columns[:-1] + last - columns[-1]
        mask = attention_mask.gather(1, gather.clamp_min(0)) & (gather >= 0)
        prompt = input_ids.gather(1, gather.clamp_min(0)).masked_fill(~mask, config.pad_token_id)
        first = mask & (mask.cumsum(-1) == 1)
        return prompt.masked_fill(first, config.bos_token_id), mask

    @can_return_tuple
    def forward(
        self, pixel_values, input_ids=None, attention_mask=None, labels=None,
        interpolate_pos_encoding=False, logits_to_keep=0, **kwargs,
    ):
        vision = self.vision_model(
            pixel_values, interpolate_pos_encoding=interpolate_pos_encoding,
            output_hidden_states=kwargs.get("output_hidden_states"), output_attentions=kwargs.get("output_attentions"),
        )
        outputs = self.text_decoder(
            input_ids=input_ids, attention_mask=attention_mask, encoder_hidden_states=vision.last_hidden_state,
            labels=labels, logits_to_keep=logits_to_keep, **kwargs,
        )
        return BlipCaptionOutput(
            loss=outputs.loss, logits=outputs.logits, image_embeds=vision.last_hidden_state,
            last_hidden_state=vision.last_hidden_state, hidden_states=vision.hidden_states, attentions=vision.attentions,
        )

    @torch.no_grad()
    def generate(self, pixel_values, input_ids=None, attention_mask=None, interpolate_pos_encoding=False, **kwargs):
        vision = self.vision_model(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding).last_hidden_state
        config = self.config.text_config
        prompt, attention_mask = self._caption_prefix(input_ids, attention_mask, vision.device, vision.shape[0])
        kwargs.setdefault("eos_token_id", config.sep_token_id)
        kwargs.setdefault("pad_token_id", config.pad_token_id)
        return self.text_decoder.generate(
            input_ids=prompt, attention_mask=attention_mask, encoder_hidden_states=vision, **kwargs,
        )


class BlipTextEncoder(TypedModelBase):
    encoder_inputs = EncoderInputTraits("input_ids", ("attention_mask", "images", "image_mask", "position_ids", "inputs_embeds"))

    config_class = BlipTextConfig
    attn_features = EAGER

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = BlipTextEmbeddings(config)
        self.layers = nn.ModuleList(
            BlipTextLayer(config, index, is_causal=False) for index in range(config.layers_hidden)
        )

    def forward(self, input_ids, attention_mask, images, image_mask=None, position_ids=None, inputs_embeds=None):
        text = self.embeddings(input_ids, position_ids, inputs_embeds)
        mask = create_bidirectional_padding_mask(self.config, text, attention_mask)
        if image_mask is not None:
            image_mask = create_bidirectional_padding_mask(self.config, text, image_mask, images)
        for layer in self.layers:
            text = layer(
                text, attention_mask=mask, encoder_hidden_states=images, encoder_attention_mask=image_mask, is_causal=False,
            )
        return text


class BlipTextModel(BlipTextEncoder):
    """Bidirectional BLIP token features with optional image conditioning."""

    _can_record_outputs = {"hidden_states": BlipTextLayer, "attentions": RobertaSelfAttn, "cross_attentions": RobertaCrossAttn}

    def __init__(self, config):
        super().__init__(config)
        self.pooler = RobertaPooler(config) if config.add_pooling_layer else None
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.token_embedding

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None,
        encoder_hidden_states=None, encoder_attention_mask=None, is_decoder=False, **kwargs,
    ):
        if is_decoder:
            raise ValueError("BlipTextModel supports bidirectional features only")
        states = super().forward(
            input_ids, attention_mask, encoder_hidden_states, encoder_attention_mask, position_ids, inputs_embeds,
        )
        return BaseModelOutputWithPooling(
            last_hidden_state=states, pooler_output=self.pooler(states) if self.pooler is not None else None,
        )


@dataclass
class BlipRetrievalOutput(ModelOutput):
    itm_score: torch.Tensor | None = None
    last_hidden_state: torch.Tensor | None = None
    question_embeds: torch.Tensor | None = None


class BlipForImageTextRetrieval(TypedModelBase):
    config_class = BlipConfig
    main_input_name = "pixel_values"
    attn_features = EAGER
    _keys_to_ignore_on_load_unexpected = [r"^text_encoder\.embeddings\.position_ids$"]

    def __init__(self, config):
        super().__init__(config)
        self.vision_model = BlipVisionModel(config.vision_config)
        self.text_encoder = BlipTextEncoder(config.text_config)
        self.vision_proj = nn.Linear(config.vision_config.hidden_size, config.image_text_hidden_size)
        self.text_proj = nn.Linear(config.text_config.hidden_size, config.image_text_hidden_size)
        self.itm_head = nn.Linear(config.text_config.hidden_size, 2)
        self.post_init()

    def get_input_embeddings(self):
        return self.text_encoder.embeddings.token_embedding

    @can_return_tuple
    def forward(
        self, input_ids, pixel_values, attention_mask=None, use_itm_head=True, interpolate_pos_encoding=False, **kwargs,
    ):
        images = self.vision_model(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding).last_hidden_state
        text = self.text_encoder(input_ids, attention_mask, images if use_itm_head else None)
        if use_itm_head:
            scores = self.itm_head(text[:, 0])
        else:
            image_features = F.normalize(self.vision_proj(images[:, 0]), dim=-1)
            text_features = F.normalize(self.text_proj(text[:, 0]), dim=-1)
            scores = image_features @ text_features.T
        return BlipRetrievalOutput(itm_score=scores, last_hidden_state=images, question_embeds=text)


class BlipForQuestionAnswering(BlipForConditionalGeneration):
    forward_traits = ForwardTraits(attention_mask=True, inputs_embeds=True)
    objective = Objective.QUESTION_ANSWERING
    _keys_to_ignore_on_load_unexpected = [
        *BlipForConditionalGeneration._keys_to_ignore_on_load_unexpected,
        *BlipForImageTextRetrieval._keys_to_ignore_on_load_unexpected,
    ]

    question_encoder_class = BlipTextEncoder

    def _encode_question(self, input_ids, pixel_values, attention_mask, interpolate_pos_encoding):
        vision = self.vision_model(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding)
        return vision.last_hidden_state, self.text_encoder(input_ids, attention_mask, vision.last_hidden_state)

    @can_return_tuple
    def forward(
        self, input_ids, pixel_values, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
        labels=None, interpolate_pos_encoding=False, **kwargs,
    ):
        if decoder_input_ids is None and labels is None:
            raise ValueError("Provide decoder_input_ids or labels for BLIP answers")
        images, question = self._encode_question(input_ids, pixel_values, attention_mask, interpolate_pos_encoding)
        if decoder_input_ids is None:
            decoder_input_ids = labels.masked_fill(labels == -100, self.config.text_config.pad_token_id)
        outputs = self.text_decoder(
            input_ids=decoder_input_ids,
            attention_mask=decoder_attention_mask, encoder_hidden_states=question, labels=labels, **kwargs,
        )
        return BlipCaptionOutput(
            loss=outputs.loss, logits=outputs.logits, image_embeds=images, last_hidden_state=images,
        )

    @torch.no_grad()
    def generate(self, input_ids, pixel_values, attention_mask=None, interpolate_pos_encoding=False, **kwargs):
        _, question = self._encode_question(input_ids, pixel_values, attention_mask, interpolate_pos_encoding)
        config = self.config.text_config
        kwargs.setdefault("eos_token_id", config.sep_token_id)
        kwargs.setdefault("pad_token_id", config.pad_token_id)
        return self.text_decoder.generate(
            input_ids=input_ids.new_full((input_ids.shape[0], 1), config.bos_token_id),
            encoder_hidden_states=question, **kwargs,
        )


class BlipModel(TypedModelBase):
    """Score independent batches of images and text in a shared feature space."""

    image_inputs = EncoderInputTraits("pixel_values", ("interpolate_pos_encoding",))

    config_class = BlipConfig
    attn_features = EAGER

    def __init__(self, config):
        super().__init__(config)
        self.vision_model = BlipVisionModel(config.vision_config)
        self.text_model = BlipTextModel(config.text_config)
        self.visual_projection = nn.Linear(config.vision_config.hidden_size, config.projection_dim, bias=False)
        self.text_projection = nn.Linear(config.text_config.hidden_size, config.projection_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(float(config.logit_scale_init_value)))
        self.post_init()

    def get_input_embeddings(self):
        return self.text_model.get_input_embeddings()

    @can_return_tuple
    def get_text_features(self, input_ids, attention_mask=None, position_ids=None, **kwargs):
        text = self.text_model(input_ids, attention_mask, position_ids, return_dict=True, **kwargs)
        text.pooler_output = self.text_projection(text.pooler_output)
        return text

    @can_return_tuple
    def get_image_features(self, pixel_values, interpolate_pos_encoding=False, **kwargs):
        vision = self.vision_model(pixel_values, interpolate_pos_encoding, return_dict=True, **kwargs)
        vision.pooler_output = self.visual_projection(vision.pooler_output)
        return vision

    @can_return_tuple
    def forward(self, input_ids=None, pixel_values=None, attention_mask=None, position_ids=None,
                return_loss=False, interpolate_pos_encoding=False, **kwargs):
        vision = self.vision_model(pixel_values, interpolate_pos_encoding, return_dict=True, **kwargs)
        text = self.text_model(input_ids, attention_mask, position_ids, return_dict=True, **kwargs)
        images = F.normalize(self.visual_projection(vision.pooler_output), dim=-1)
        words = F.normalize(self.text_projection(text.pooler_output), dim=-1)
        scores = (words @ images.to(words.device).T) * self.logit_scale.exp().to(words.device)
        return CLIPOutput(
            loss=image_text_contrastive_loss(scores) if return_loss else None,
            logits_per_text=scores, logits_per_image=scores.T, text_embeds=words, image_embeds=images,
            text_model_output=text, vision_model_output=vision,
        )
