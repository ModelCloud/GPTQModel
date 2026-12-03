# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import torch
from torch import nn
from transformers.activations import ACT2FN
from transformers.cache_utils import DynamicCache, EncoderDecoderCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_bidirectional_mask, create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions, CausalLMOutputWithCrossAttentions
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from ..native.roberta.configuration_roberta import RobertaConfig
from ..native.roberta.modeling_roberta import RobertaEmbeddings, RobertaEncoder, RobertaLMHead, RobertaPreTrainedModel
from .configuration import (
    BertConfig,
    BertGenerationConfig,
    BigBirdConfig,
    CamembertConfig,
    Data2VecTextConfig,
    ElectraConfig,
    ErnieConfig,
    RoFormerConfig,
    XLMRobertaConfig,
)


class _AbsoluteEmbeddings(nn.Module):
    def __init__(self, config, width):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, width, padding_idx=config.pad_token_id)
        self.scale = width**0.5 if getattr(config, "rescale_embeddings", False) else 1.0
        if config.model_type != "roformer":
            self.position_embeddings = nn.Embedding(config.max_position_embeddings, width)
        if config.model_type != "bert-generation":
            self.token_type_embeddings = nn.Embedding(config.type_vocab_size, width)
        if getattr(config, "use_task_id", False):
            self.task_type_embeddings = nn.Embedding(config.task_type_vocab_size, width)
        self.LayerNorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, input_ids, inputs_embeds, position_ids, token_type_ids, task_type_ids):
        hidden = self.word_embeddings(input_ids) if inputs_embeds is None else inputs_embeds
        hidden = hidden * self.scale
        for name, ids in (("token_type_embeddings", token_type_ids), ("task_type_embeddings", task_type_ids)):
            bank = getattr(self, name, None)
            if bank is not None:
                hidden = hidden + bank.weight[0] if ids is None else hidden + bank(ids)
        if hasattr(self, "position_embeddings"):
            hidden = hidden + self.position_embeddings(position_ids)
        return self.dropout(self.LayerNorm(hidden))


class _Backbone(RobertaPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.relative_to_pad = config.model_type in {"roberta", "camembert", "xlm-roberta", "data2vec-text"}
        width = getattr(config, "embedding_size", config.hidden_size)
        self.embeddings = RobertaEmbeddings(config) if self.relative_to_pad else _AbsoluteEmbeddings(config, width)
        if width != config.hidden_size:
            self.embeddings_project = nn.Linear(width, config.hidden_size)
        self.encoder = RobertaEncoder(config)
        if config.model_type == "big_bird":
            self.pooler = nn.Linear(config.hidden_size, config.hidden_size)
            if not config.use_bias:
                for layer in self.encoder.layer:
                    for attention in (layer.attention, getattr(layer, "crossattention", None)):
                        if attention is not None:
                            for linear in (attention.self.query, attention.self.key, attention.self.value):
                                linear.register_parameter("bias", None)
        if config.model_type == "roformer":
            from .rotary import RotaryAttention, sinusoidal_positions

            self.encoder.embed_positions = sinusoidal_positions(config)
            for index, layer in enumerate(self.encoder.layer):
                layer.attention.self = RotaryAttention(config, index)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, value):
        self.embeddings.word_embeddings = value

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        token_type_ids=None,
        task_type_ids=None,
        inputs_embeds=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        cache=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
            if encoder_hidden_states is not None:
                cache = EncoderDecoderCache(cache, DynamicCache(config=self.config))
        offset = cache.get_seq_length() if cache is not None else 0
        inputs = input_ids if input_ids is not None else inputs_embeds
        if self.relative_to_pad:
            hidden = self.embeddings(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                token_type_ids=token_type_ids,
                position_ids=position_ids,
                cache_length=offset,
            )
        else:
            if position_ids is None:
                position_ids = torch.arange(inputs.shape[1], device=inputs.device)[None] + offset
            hidden = self.embeddings(input_ids, inputs_embeds, position_ids, token_type_ids, task_type_ids)
        if hasattr(self, "embeddings_project"):
            hidden = self.embeddings_project(hidden)
        mask = create_causal_mask(self.config, hidden, attention_mask, cache, position_ids)
        if encoder_attention_mask is not None:
            encoder_attention_mask = create_bidirectional_mask(
                self.config, hidden, encoder_attention_mask, encoder_hidden_states=encoder_hidden_states
            )
        if hasattr(self.encoder, "embed_positions"):
            kwargs["rotary_angles"] = self.encoder.embed_positions(position_ids)
        outputs = self.encoder(
            hidden,
            attention_mask=mask,
            cache=cache,
            use_cache=use_cache,
            position_ids=position_ids,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            **kwargs,
        )
        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=outputs.last_hidden_state, cache=outputs.cache
        )


class _PredictionTransform(nn.Module):
    def __init__(self, config, output_width):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, output_width)
        self.LayerNorm = nn.LayerNorm(output_width, eps=config.layer_norm_eps)
        self.activation = ACT2FN[config.hidden_act]

    def forward(self, hidden):
        return self.LayerNorm(self.activation(self.dense(hidden)))


class _PredictionHead(nn.Module):
    def __init__(self, config, with_transform):
        super().__init__()
        width = getattr(config, "embedding_size", config.hidden_size)
        self.transform = _PredictionTransform(config, width) if with_transform else nn.Identity()
        self.decoder = nn.Linear(width, config.vocab_size)
        self.bias = self.decoder.bias

    def forward(self, hidden):
        return self.decoder(self.transform(hidden))


class _Decoder(RobertaPreTrainedModel, GenerationMixin):
    backbone_class = _Backbone
    head_path = "lm_head"
    base_model_prefix = "roberta"
    config_class = RobertaConfig
    _tied_weights_keys = {
        "lm_head.decoder.weight": "roberta.embeddings.word_embeddings.weight",
        "lm_head.decoder.bias": "lm_head.bias",
    }

    def __init__(self, config):
        if not config.is_decoder:
            raise ValueError(
                f"{config.model_type} quantization requires an autoregressive checkpoint with is_decoder=true"
            )
        super().__init__(config)
        setattr(self, self.base_model_prefix, self.backbone_class(config))
        if self.head_path == "cls.predictions":
            self.cls = nn.Module()
            self.cls.predictions = _PredictionHead(config, with_transform=True)
        elif self.head_path == "generator_lm_head":
            self.generator_predictions = _PredictionTransform(config, config.embedding_size)
            self.generator_lm_head = nn.Linear(config.embedding_size, config.vocab_size)
        elif config.model_type == "bert-generation":
            self.lm_head = _PredictionHead(config, with_transform=False)
        else:
            self.lm_head = RobertaLMHead(config)
        self.post_init()

    def get_output_embeddings(self):
        head = self.get_submodule(self.head_path)
        return getattr(head, "decoder", head)

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
        labels=None,
        cache=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
            cache=cache,
            use_cache=use_cache,
            **kwargs,
        )
        selection = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        hidden = outputs.last_hidden_state[:, selection]
        if self.head_path == "generator_lm_head":
            hidden = self.generator_predictions(hidden)
        logits = self.get_submodule(self.head_path)(hidden)
        loss = None if labels is None else self.loss_function(logits, labels, self.config.vocab_size, **kwargs)
        return CausalLMOutputWithCrossAttentions(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            cross_attentions=outputs.cross_attentions,
        )


class RobertaForCausalLM(_Decoder):
    config_class = RobertaConfig


class CamembertForCausalLM(_Decoder):
    config_class = CamembertConfig


class XLMRobertaForCausalLM(_Decoder):
    config_class = XLMRobertaConfig


class Data2VecTextForCausalLM(_Decoder):
    config_class = Data2VecTextConfig
    base_model_prefix = "data2vec_text"
    _tied_weights_keys = {
        **_Decoder._tied_weights_keys,
        "lm_head.decoder.weight": "data2vec_text.embeddings.word_embeddings.weight",
    }


class BertLMHeadModel(_Decoder):
    config_class = BertConfig
    head_path = "cls.predictions"
    base_model_prefix = "bert"
    _tied_weights_keys = {
        "cls.predictions.decoder.weight": "bert.embeddings.word_embeddings.weight",
        "cls.predictions.decoder.bias": "cls.predictions.bias",
    }


class BertGenerationDecoder(_Decoder):
    config_class = BertGenerationConfig
    base_model_prefix = "bert"
    _tied_weights_keys = {
        **_Decoder._tied_weights_keys,
        "lm_head.decoder.weight": "bert.embeddings.word_embeddings.weight",
    }


class ErnieForCausalLM(BertLMHeadModel):
    config_class = ErnieConfig
    base_model_prefix = "ernie"
    _tied_weights_keys = {
        **BertLMHeadModel._tied_weights_keys,
        "cls.predictions.decoder.weight": "ernie.embeddings.word_embeddings.weight",
    }


class ElectraForCausalLM(_Decoder):
    config_class = ElectraConfig
    head_path = "generator_lm_head"
    base_model_prefix = "electra"
    _tied_weights_keys = {"generator_lm_head.weight": "electra.embeddings.word_embeddings.weight"}


class BigBirdForCausalLM(BertLMHeadModel):
    config_class = BigBirdConfig

    def __init__(self, config):
        if config.attention_type != "original_full":
            raise ValueError("BigBird decoder quantization requires causal original_full attention")
        super().__init__(config)


class RoFormerForCausalLM(BertLMHeadModel):
    config_class = RoFormerConfig
    base_model_prefix = "roformer"
    _tied_weights_keys = {
        **BertLMHeadModel._tied_weights_keys,
        "cls.predictions.decoder.weight": "roformer.embeddings.word_embeddings.weight",
    }
