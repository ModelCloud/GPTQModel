# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""RoBERTa encoder, optional autoregressive decoder, and predictive heads."""

import torch
from torch import nn
from torch.nn import functional as F
from ...runtime import DynamicCache, EncoderDecoderCache
from ...runtime import GenerationMixin
from ...runtime import create_bidirectional_mask, create_causal_mask

from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import encoder_eager_attention as eager_attention_forward
from gptqmodel_torch.nn import positions_from_nonpadding_ids

from ...runtime import (
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutputWithPastAndCrossAttentions,
    BaseModelOutputWithPoolingAndCrossAttentions,
    CausalLMOutputWithCrossAttentions,
    GradientCheckpointingLayer,
    MaskedLMOutput,
    MultipleChoiceModelOutput,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutput,
    TokenClassifierOutput,
    can_return_tuple,
    capture_outputs,
    deprecate_kwarg,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ..auto import NativeModelBase
from .configuration_roberta import RobertaConfig


class RobertaEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.hidden_size
        self.padding_idx = config.pad_token_id
        self.token_embedding = nn.Embedding(config.vocab, width, self.padding_idx)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, width)
        self.LayerNorm = nn.LayerNorm(width, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, width, self.padding_idx)
        positions = torch.arange(config.max_position_embeddings).unsqueeze(0)
        self.register_buffer("position_ids", positions, persistent=False)
        self.register_buffer("token_type_ids", torch.zeros_like(positions), persistent=False)

    def rebuild_non_persistent_buffers(self):
        positions = torch.arange(self.position_embeddings.num_embeddings).unsqueeze(0)
        return {
            "position_ids": positions,
            "token_type_ids": torch.zeros_like(positions),
        }

    def forward(self, input_ids=None, token_type_ids=None, position_ids=None, inputs_embeds=None, cache_length=0):
        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)
        if position_ids is None:
            if input_ids is None:
                position_ids = self.position_ids[:, : inputs_embeds.size(1)] + self.padding_idx + 1
            else:
                position_ids = positions_from_nonpadding_ids(input_ids, self.padding_idx, cache_length)
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(position_ids)
        hidden = inputs_embeds + self.token_type_embeddings(token_type_ids)
        return self.dropout(self.LayerNorm(hidden + self.position_embeddings(position_ids)))


class _ProjectedAttention(nn.Module):
    def __init__(self, config, is_causal=False, layer_idx=None, *, source_width=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_attention_heads = config.attention_heads
        self.head_dim = config.hidden_size // self.num_attention_heads
        self.is_causal = is_causal
        self.scaling = self.head_dim**-0.5
        self.attention_head_size = self.head_dim
        source_width = config.hidden_size if source_width is None else source_width
        self.q = nn.Linear(config.hidden_size, config.hidden_size)
        self.k = nn.Linear(source_width, config.hidden_size)
        self.v = nn.Linear(source_width, config.hidden_size)
        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)

    def forward(self, hidden_states, attention_mask=None, cache=None, encoder_hidden_states=None, **kwargs):
        def heads(tensor):
            return tensor.unflatten(-1, (self.num_attention_heads, self.head_dim)).transpose(1, 2)

        cross = encoder_hidden_states is not None
        source = encoder_hidden_states if cross else hidden_states
        store = cache
        if hasattr(cache, "cross_attention_cache"):
            store = cache.cross_attention_cache if cross else cache.self_attention_cache
        q = heads(self.q(hidden_states))
        if cross and hasattr(cache, "cross_attention_cache") and cache.is_updated.get(self.layer_idx):
            layer = store.layers[self.layer_idx]
            k, v = layer.keys, layer.values
        else:
            k, v = heads(self.k(source)), heads(self.v(source))
            if store is not None:
                k, v = store.update(k, v, self.layer_idx)
                if cross and hasattr(cache, "cross_attention_cache"):
                    cache.is_updated[self.layer_idx] = True
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        result, weights = attention(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            dropout=self.dropout.p if self.training else 0.0,
            **kwargs,
        )
        return result.reshape_as(hidden_states), weights


class RobertaSelfAttention(_ProjectedAttention):
    pass


class RobertaCrossAttention(_ProjectedAttention):
    pass


class RobertaOutput(nn.Module):
    def __init__(self, config, input_size):
        super().__init__()
        self.out = nn.Linear(input_size, config.hidden_size)
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(self, x, residual):
        return self.LayerNorm(self.dropout(self.out(x)) + residual)


class RobertaFFNOutput(RobertaOutput):
    def __init__(self, config, input_size):
        super().__init__(config, input_size)
        self.down = nn.Linear(input_size, config.hidden_size)
        del self.out

    def forward(self, x, residual):
        return self.LayerNorm(self.dropout(self.down(x)) + residual)


class RobertaAttention(nn.Module):
    def __init__(self, config, is_causal=False, layer_idx=None, is_cross_attention=False, *, source_width=None):
        super().__init__()
        kind = RobertaCrossAttention if is_cross_attention else RobertaSelfAttention
        self.self = kind(config, is_causal=is_causal, layer_idx=layer_idx, source_width=source_width)
        self.output = RobertaOutput(config, config.hidden_size)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        cache=None,
        **kwargs,
    ):
        mask = encoder_attention_mask if encoder_hidden_states is not None else attention_mask
        context, _ = self.self(
            hidden_states, attention_mask=mask, cache=cache, encoder_hidden_states=encoder_hidden_states, **kwargs
        )
        return self.output(context, hidden_states)


class RobertaIntermediate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up = nn.Linear(config.hidden_size, config.intermediate_size)
        self.intermediate_act_fn = (
            ACT2FN[config.hidden_act] if isinstance(config.hidden_act, str) else config.hidden_act
        )

    def forward(self, hidden_states):
        return self.intermediate_act_fn(self.up(hidden_states))


class RobertaLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attention = RobertaAttention(config, is_causal=config.is_decoder, layer_idx=layer_idx)
        if config.add_cross_attention:
            self.crossattention = RobertaAttention(config, layer_idx=layer_idx, is_cross_attention=True)
        self.intermediate = RobertaIntermediate(config)
        self.output = RobertaFFNOutput(config, config.intermediate_size)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        cache=None,
        **kwargs,
    ):
        hidden = self.attention(hidden_states, attention_mask=attention_mask, cache=cache, **kwargs)
        if encoder_hidden_states is not None:
            hidden = self.crossattention(
                hidden,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                cache=cache,
                **kwargs,
            )
        return self.output(self.intermediate(hidden), hidden)


class RobertaEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        self.layer = nn.ModuleList(RobertaLayer(config, i) for i in range(config.layers_hidden))

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        cache=None,
        use_cache=None,
        **kwargs,
    ):
        for layer in self.layer:
            hidden_states = layer(
                hidden_states,
                attention_mask=attention_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                cache=cache,
                **kwargs,
            )
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=hidden_states, cache=cache)


class RobertaPooler(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.Tanh()

    def forward(self, x):
        return self.activation(self.dense(x[:, 0]))


class RobertaModelBase(NativeModelBase):
    _can_record_outputs = {
        "hidden_states": RobertaLayer,
        "attentions": RobertaSelfAttention,
        "cross_attentions": RobertaCrossAttention,
    }
    config_class = RobertaConfig
    base_model_prefix = "roberta"
    _supports_sdpa = True
    _supports_attention_backend = True
    supports_gradient_checkpointing = True
    _no_split_modules = ["RobertaLayer"]


class RobertaModel(RobertaModelBase):
    def __init__(self, config, add_pooling_layer=True):
        super().__init__(config)
        self.embeddings = RobertaEmbeddings(config)
        self.encoder = RobertaEncoder(config)
        self.pooler = RobertaPooler(config) if add_pooling_layer else None
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.token_embedding

    def set_input_embeddings(self, value):
        self.embeddings.token_embedding = value

    @deprecate_kwarg("past_key_values", version="5.30", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        cache=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide one input representation.")
        if self.config.is_decoder and use_cache and cache is None:
            cache = DynamicCache(config=self.config)
            if self.config.add_cross_attention:
                cache = EncoderDecoderCache(cache, DynamicCache(config=self.config))
        past = cache.get_seq_length() if cache is not None else 0
        x = self.embeddings(input_ids, token_type_ids, position_ids, inputs_embeds, past)
        if self.config.is_decoder:
            mask = create_causal_mask(self.config, x, attention_mask, cache, position_ids)
        else:
            mask = create_bidirectional_mask(self.config, x, attention_mask)
        encoder_mask = None
        if encoder_hidden_states is not None:
            encoder_mask = create_bidirectional_mask(self.config, x, encoder_attention_mask, encoder_hidden_states)
        result = self.encoder(
            x,
            attention_mask=mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_mask,
            cache=cache,
            use_cache=use_cache,
            **kwargs,
        )
        x = result.last_hidden_state
        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=x, pooler_output=self.pooler(x) if self.pooler is not None else None, cache=result.cache
        )


class RobertaLMHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.decoder = nn.Linear(config.hidden_size, config.vocab)
        self.bias = self.decoder.bias

    def forward(self, hidden_states):
        return self.decoder(self.layer_norm(F.gelu(self.dense(hidden_states))))


class _RobertaLanguageModel(RobertaModelBase):
    _tied_weights_keys = {
        "lm_head.decoder.weight": "roberta.embeddings.token_embedding.weight",
        "lm_head.decoder.bias": "lm_head.bias",
    }

    def __init__(self, config):
        super().__init__(config)
        self.roberta = RobertaModel(config, add_pooling_layer=False)
        self.lm_head = RobertaLMHead(config)
        self.post_init()

    def get_output_embeddings(self):
        return self.lm_head.decoder

    def set_output_embeddings(self, value):
        self.lm_head.decoder = value
        self.lm_head.bias = value.bias


class RobertaForCausalLM(_RobertaLanguageModel, GenerationMixin):
    @deprecate_kwarg("past_key_values", version="5.30", new_name="cache")
    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        labels=None,
        cache=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        out = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            cache=cache,
            use_cache=False if labels is not None else use_cache,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(out.last_hidden_state, logits_to_keep))
        loss = self.loss_function(logits, labels, self.config.vocab, **kwargs) if labels is not None else None
        return CausalLMOutputWithCrossAttentions(
            loss=loss,
            logits=logits,
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            cross_attentions=out.cross_attentions,
        )


class RobertaForMaskedLM(_RobertaLanguageModel):
    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        labels=None,
        **kwargs,
    ):
        out = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            **kwargs,
        )
        logits = self.lm_head(out.last_hidden_state)
        loss = F.cross_entropy(logits.flatten(0, -2), labels.flatten()) if labels is not None else None
        return MaskedLMOutput(loss=loss, logits=logits, hidden_states=out.hidden_states, attentions=out.attentions)


class RobertaForMultipleChoice(RobertaModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.roberta = RobertaModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, 1)
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        token_type_ids=None,
        attention_mask=None,
        labels=None,
        position_ids=None,
        inputs_embeds=None,
        **kwargs,
    ):
        choices = (input_ids if input_ids is not None else inputs_embeds).shape[1]

        def flatten(value):
            return value.flatten(0, 1) if value is not None else None

        out = self.roberta(
            flatten(input_ids),
            attention_mask=flatten(attention_mask),
            position_ids=flatten(position_ids),
            token_type_ids=flatten(token_type_ids),
            inputs_embeds=flatten(inputs_embeds),
            **kwargs,
        )
        logits = self.classifier(self.dropout(out.pooler_output)).reshape(-1, choices)
        loss = F.cross_entropy(logits, labels) if labels is not None else None
        return MultipleChoiceModelOutput(
            loss=loss, logits=logits, hidden_states=out.hidden_states, attentions=out.attentions
        )


class RobertaClassificationHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(
            config.hidden_dropout_prob if config.classifier_dropout is None else config.classifier_dropout
        )
        self.out_proj = nn.Linear(config.hidden_size, config.labels)

    def forward(self, x):
        x = self.dense(self.dropout(x[:, 0])).tanh()
        return self.out_proj(self.dropout(x))


class RobertaForSequenceClassification(RobertaModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.labels
        self.roberta = RobertaModel(config, add_pooling_layer=False)
        self.classifier = RobertaClassificationHead(config)
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
        labels=None,
        **kwargs,
    ):
        out = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        logits = self.classifier(out.last_hidden_state)
        loss = (
            self.loss_function(labels=labels, pooled_logits=logits, config=self.config) if labels is not None else None
        )
        return SequenceClassifierOutput(
            loss=loss, logits=logits, hidden_states=out.hidden_states, attentions=out.attentions
        )


class RobertaForTokenClassification(RobertaModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.labels
        self.roberta = RobertaModel(config, add_pooling_layer=False)
        self.dropout = nn.Dropout(
            config.hidden_dropout_prob if config.classifier_dropout is None else config.classifier_dropout
        )
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
        labels=None,
        **kwargs,
    ):
        out = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        logits = self.classifier(self.dropout(out.last_hidden_state))
        loss = F.cross_entropy(logits.flatten(0, -2), labels.flatten()) if labels is not None else None
        return TokenClassifierOutput(
            loss=loss, logits=logits, hidden_states=out.hidden_states, attentions=out.attentions
        )


class RobertaForQuestionAnswering(RobertaModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.roberta = RobertaModel(config, add_pooling_layer=False)
        self.qa_outputs = nn.Linear(config.hidden_size, config.labels)
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
        start_positions=None,
        end_positions=None,
        **kwargs,
    ):
        out = self.roberta(
            input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            **kwargs,
        )
        start, end = (v.contiguous() for v in self.qa_outputs(out.last_hidden_state).unbind(-1))
        loss = None
        if start_positions is not None and end_positions is not None:
            loss = self.loss_function(start, end, start_positions, end_positions, **kwargs)
        return QuestionAnsweringModelOutput(
            loss=loss, start_logits=start, end_logits=end, hidden_states=out.hidden_states, attentions=out.attentions
        )


__all__ = [
    "RobertaForCausalLM",
    "RobertaForMaskedLM",
    "RobertaForMultipleChoice",
    "RobertaForQuestionAnswering",
    "RobertaForSequenceClassification",
    "RobertaForTokenClassification",
    "RobertaModel",
    "RobertaModelBase",
]
