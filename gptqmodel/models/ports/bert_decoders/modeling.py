# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import torch
from torch import nn

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.bert_layers import BertPredictionTransform, CharacterEmbeddings, RemBertPredictionHead
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.roberta.configuration_roberta import RobertaConfig
from ..native.roberta.modeling_roberta import RobertaEmbeddings, RobertaEncoder, RobertaLMHead, RobertaModelBase
from ..runtime import (
    BaseModelOutputWithPastAndCrossAttentions,
    CausalLMOutputWithCrossAttentions,
    DynamicCache,
    EncoderDecoderCache,
    GenerationMixin,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_mask,
    create_causal_mask,
    merge_with_config_defaults,
)
from .configuration import (
    BertConfig,
    BertGenerationConfig,
    BigBirdConfig,
    CamembertConfig,
    Data2VecTextConfig,
    ElectraConfig,
    ErnieConfig,
    MegatronBertConfig,
    Positions,
    Prediction,
    RemBertConfig,
    RobertaPreLayerNormConfig,
    RoCBertConfig,
    RoFormerConfig,
    XLMRobertaConfig,
    XLMRobertaXLConfig,
    XmodConfig,
    decoder_traits,
)


class _AbsoluteEmbeddings(nn.Module):
    def __init__(self, config, width):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab, width, padding_idx=config.pad_token_id)
        self.scale = width**0.5 if config.rescale_embeddings else 1.0
        self.position_embeddings = None
        self.token_type_embeddings = None
        self.task_type_embeddings = None
        traits = decoder_traits(config)
        if traits.positions is Positions.ABSOLUTE:
            self.position_embeddings = nn.Embedding(config.max_position_embeddings, width)
        if traits.token_types:
            self.token_type_embeddings = nn.Embedding(config.type_vocab_size, width)
        if config.use_task_id:
            self.task_type_embeddings = nn.Embedding(config.task_type_vocab_size, width)
        self.LayerNorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, input_ids, inputs_embeds, position_ids, token_type_ids, task_type_ids):
        hidden = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if self.scale != 1.0:
            hidden = hidden * self.scale
        for bank, ids in ((self.token_type_embeddings, token_type_ids), (self.task_type_embeddings, task_type_ids)):
            if bank is not None:
                hidden = hidden + bank.weight[0] if ids is None else hidden + bank(ids)
        if self.position_embeddings is not None:
            hidden = hidden + self.position_embeddings(position_ids)
        return self.dropout(self.LayerNorm(hidden))


class _CharacterEmbeddings(_AbsoluteEmbeddings, CharacterEmbeddings):
    def __init__(self, config):
        super().__init__(config, config.hidden_size)
        self.configure_character_features(config.to_dict())

    def forward(self, input_ids, inputs_embeds, position_ids, token_type_ids, task_type_ids, shape_ids, sound_ids):
        chars = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        chars, features = self.character_features(chars, shape_ids, sound_ids)
        hidden = super().forward(None, chars, position_ids, token_type_ids, task_type_ids)
        return self.combine_character_features(hidden, features)


class _Backbone(RobertaModelBase):
    def __init__(self, config):
        super().__init__(config)
        traits = decoder_traits(config)
        self.relative_to_pad = traits.positions is Positions.PAD_RELATIVE
        self.character_inputs = traits.character_inputs
        width = config.input_embedding_size
        if self.relative_to_pad:
            self.embeddings = RobertaEmbeddings(config)
        elif self.character_inputs:
            self.embeddings = _CharacterEmbeddings(config)
        else:
            self.embeddings = _AbsoluteEmbeddings(config, width)
        self.has_embeddings_project = width != config.hidden_size and not traits.encoder_input_mapping
        if self.has_embeddings_project:
            self.embeddings_project = nn.Linear(width, config.hidden_size)
        self.final_norm = traits.pre_norm.final if traits.pre_norm else None
        if traits.language_adapters:
            from .adapters import AdapterEncoder

            self.encoder = AdapterEncoder(config)
            if config.pre_norm:
                self.final_norm = "encoder.LayerNorm"
                self.encoder.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        elif self.final_norm:
            from .prenorm import PreNormEncoder

            self.encoder = PreNormEncoder(config)
            self.set_submodule(self.final_norm, nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps))
            if not traits.pre_norm.normalize_embeddings:
                self.embeddings.LayerNorm = nn.Identity()
        else:
            self.encoder = RobertaEncoder(config)
        self.has_embedding_hidden_mapping = traits.encoder_input_mapping
        if self.has_embedding_hidden_mapping:
            self.encoder.embedding_hidden_mapping_in = nn.Linear(width, config.hidden_size)
        if traits.pooler:
            self.pooler = nn.Linear(config.hidden_size, config.hidden_size)
        if traits.configurable_qkv_bias and not config.use_bias:
            for layer in self.encoder.layer:
                attentions = (
                    (layer.attention, layer.cross_attn) if config.add_cross_attention else (layer.attention,)
                )
                for attn in attentions:
                    for linear in (attn.self.q, attn.self.k, attn.self.v):
                        linear.register_parameter("bias", None)
        self.has_embed_positions = traits.positions is Positions.ROTARY
        if self.has_embed_positions:
            from .rotary import RotaryAttn, sinusoidal_positions

            self.encoder.embed_positions = sinusoidal_positions(config)
            for index, layer in enumerate(self.encoder.layer):
                layer.attention.self = RotaryAttn(config, index)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.token_embedding

    def set_input_embeddings(self, value):
        self.embeddings.token_embedding = value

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
        if not self.config.is_decoder:
            use_cache = False
            cache = None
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
            if self.character_inputs:
                hidden = self.embeddings(
                    input_ids,
                    inputs_embeds,
                    position_ids,
                    token_type_ids,
                    task_type_ids,
                    kwargs.pop("input_shape_ids", None),
                    kwargs.pop("input_pronunciation_ids", None),
                )
            else:
                hidden = self.embeddings(input_ids, inputs_embeds, position_ids, token_type_ids, task_type_ids)
        if self.has_embeddings_project:
            hidden = self.embeddings_project(hidden)
        if self.has_embedding_hidden_mapping:
            hidden = self.encoder.embedding_hidden_mapping_in(hidden)
        if self.config.is_decoder:
            mask = create_causal_mask(self.config, hidden, attention_mask, cache, position_ids)
        else:
            mask = create_bidirectional_mask(self.config, hidden, attention_mask)
        if encoder_attention_mask is not None:
            encoder_attention_mask = create_bidirectional_mask(
                self.config, hidden, encoder_attention_mask, encoder_hidden_states=encoder_hidden_states
            )
        if self.has_embed_positions:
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
            last_hidden_state=self.get_submodule(self.final_norm)(outputs.last_hidden_state)
            if self.final_norm
            else outputs.last_hidden_state,
            cache=outputs.cache,
        )


class BertPredictionHead(nn.Module):
    def __init__(self, config, with_transform):
        super().__init__()
        width = config.embedding_size
        self.transform = (
            BertPredictionTransform(config.hidden_size, width, config.layer_norm_eps, ACT2FN[config.hidden_act])
            if with_transform else nn.Identity()
        )
        self.decoder = nn.Linear(width, config.vocab)
        self.bias = self.decoder.bias

    def forward(self, hidden):
        return self.decoder(self.transform(hidden))


class _Decoder(RobertaModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    backbone_class = _Backbone
    head_path = "lm_head"
    base_model_prefix = "roberta"
    config_class = RobertaConfig
    _tied_weights_keys = {
        "lm_head.decoder.weight": "roberta.embeddings.token_embedding.weight",
        "lm_head.decoder.bias": "lm_head.bias",
    }

    def __init__(self, config):
        if not config.is_decoder:
            raise ValueError(
                "Decoder quantization requires an autoregressive checkpoint with is_decoder=true"
            )
        super().__init__(config)
        setattr(self, self.base_model_prefix, self.backbone_class(config))
        prediction = decoder_traits(config).prediction
        self.has_generator_transform = prediction is Prediction.GENERATOR
        if prediction in (Prediction.TRANSFORM, Prediction.PROJECTED):
            self.cls = nn.Module()
            self.cls.predictions = (
                RemBertPredictionHead(
                    config.hidden_size, config.output_embedding_size, config.layer_norm_eps,
                    ACT2FN[config.hidden_act], config.vocab,
                )
                if prediction is Prediction.PROJECTED
                else BertPredictionHead(config, with_transform=True)
            )
        elif self.has_generator_transform:
            self.generator_predictions = BertPredictionTransform(
                config.hidden_size, config.embedding_size, config.layer_norm_eps, ACT2FN["gelu"]
            )
            self.generator_lm_head = nn.Linear(config.embedding_size, config.vocab)
        elif prediction is Prediction.DIRECT:
            self.lm_head = BertPredictionHead(config, with_transform=False)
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
        if self.has_generator_transform:
            hidden = self.generator_predictions(hidden)
        logits = self.get_submodule(self.head_path)(hidden)
        loss = None if labels is None else self.loss_function(logits, labels, self.config.vocab, **kwargs)
        return CausalLMOutputWithCrossAttentions(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            cross_attentions=outputs.cross_attentions,
        )


class RobertaForCausalLM(_Decoder):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = RobertaConfig


class CamembertForCausalLM(_Decoder):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = CamembertConfig


class XLMRobertaForCausalLM(_Decoder):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = XLMRobertaConfig


class Data2VecTextForCausalLM(_Decoder):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = Data2VecTextConfig
    base_model_prefix = "data2vec_text"
    _tied_weights_keys = {
        **_Decoder._tied_weights_keys,
        "lm_head.decoder.weight": "data2vec_text.embeddings.token_embedding.weight",
    }


class BertLMHeadModel(_Decoder):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = BertConfig
    head_path = "cls.predictions"
    base_model_prefix = "bert"
    _tied_weights_keys = {
        "cls.predictions.decoder.weight": "bert.embeddings.token_embedding.weight",
        "cls.predictions.decoder.bias": "cls.predictions.bias",
    }


class BertGenerationDecoder(_Decoder):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = BertGenerationConfig
    base_model_prefix = "bert"
    _tied_weights_keys = {
        **_Decoder._tied_weights_keys,
        "lm_head.decoder.weight": "bert.embeddings.token_embedding.weight",
    }


class ErnieForCausalLM(BertLMHeadModel):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = ErnieConfig
    base_model_prefix = "ernie"
    _tied_weights_keys = {
        **BertLMHeadModel._tied_weights_keys,
        "cls.predictions.decoder.weight": "ernie.embeddings.token_embedding.weight",
    }


class ElectraForCausalLM(_Decoder):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = ElectraConfig
    head_path = "generator_lm_head"
    base_model_prefix = "electra"
    _tied_weights_keys = {"generator_lm_head.weight": "electra.embeddings.token_embedding.weight"}


class BigBirdForCausalLM(BertLMHeadModel):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = BigBirdConfig

    def __init__(self, config):
        if config.attention_type != "original_full":
            raise ValueError("BigBird decoder quantization requires causal original_full attention")
        super().__init__(config)


class RoFormerForCausalLM(BertLMHeadModel):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = RoFormerConfig
    base_model_prefix = "roformer"
    _tied_weights_keys = {
        **BertLMHeadModel._tied_weights_keys,
        "cls.predictions.decoder.weight": "roformer.embeddings.token_embedding.weight",
    }


class RemBertForCausalLM(BertLMHeadModel):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = RemBertConfig
    base_model_prefix = "rembert"
    _tied_weights_keys = {}


class MegatronBertForCausalLM(BertLMHeadModel):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = MegatronBertConfig


class RobertaPreLayerNormForCausalLM(_Decoder):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = RobertaPreLayerNormConfig
    base_model_prefix = "roberta_prelayernorm"
    _tied_weights_keys = {
        **_Decoder._tied_weights_keys,
        "lm_head.decoder.weight": "roberta_prelayernorm.embeddings.token_embedding.weight",
    }


class XLMRobertaXLForCausalLM(_Decoder):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = XLMRobertaXLConfig


class RoCBertForCausalLM(BertLMHeadModel):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = RoCBertConfig
    base_model_prefix = "roc_bert"
    _tied_weights_keys = {
        **BertLMHeadModel._tied_weights_keys,
        "cls.predictions.decoder.weight": "roc_bert.embeddings.token_embedding.weight",
    }

    def prepare_inputs_for_generation(
        self, input_ids, next_sequence_length=None, cache=None, attention_mask=None, inputs_embeds=None,
        is_first_iteration=False, *, input_shape_ids=None, input_pronunciation_ids=None, **kwargs,
    ):
        values = super().prepare_inputs_for_generation(
            input_ids, next_sequence_length=next_sequence_length, cache=cache, attention_mask=attention_mask,
            inputs_embeds=inputs_embeds, is_first_iteration=is_first_iteration, **kwargs,
        )
        current = values.get("input_ids")
        if current is None:
            current = values["inputs_embeds"]
        for name, ids in (("input_shape_ids", input_shape_ids), ("input_pronunciation_ids", input_pronunciation_ids)):
            if ids is not None:
                values[name] = ids[:, -current.size(1):]
        return values


class XmodForCausalLM(_Decoder):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = XmodConfig
