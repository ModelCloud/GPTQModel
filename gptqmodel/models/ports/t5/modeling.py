# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""T5 text-to-text generation with shared token embeddings and learned relative bias."""

import math

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import softcapped_eager_attn
from gptqmodel_torch.baichuan_layers import RMSNorm
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.bart.modeling_bart import shift_tokens_right
from ..runtime import (
    BaseModelOutput,
    BaseModelOutputWithPastAndCrossAttentions,
    DynamicCache,
    EncoderDecoderCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    OutputRecorder,
    Seq2SeqLMOutput,
    Seq2SeqModelOutput,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_padding_mask,
    create_causal_mask,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from ..runtime.attention import create_position_bias_mask
from ..runtime.loss import seq2seq_logits_and_loss
from .configuration import MT5Config, T5Config, T5StackConfig, UMT5Config


class T5RelativeAttnBias(nn.Embedding):
    def __init__(self, config):
        super().__init__(config.relative_attention_num_buckets, config.attn_heads)
        self.max_distance = config.relative_attention_max_distance
        self.bidirectional = not config.is_causal

    def forward(self, query_indices, key_indices, *, consecutive=False):
        if consecutive:
            buckets = self.sequence_buckets(query_indices, key_indices)
            return self.sequence_bias(buckets, query_indices.numel(), key_indices.numel())
        distances = query_indices[:, None] - key_indices[None, :]
        return self.embed_distances(distances).permute(2, 0, 1).unsqueeze(0)

    def sequence_buckets(self, query_indices, key_indices):
        # Consecutive positions have one distance per diagonal. In increasing
        # order these run along the first row backwards, then down column zero.
        if not query_indices.numel() or not key_indices.numel():
            return query_indices.new_empty((1, 0))
        distances = torch.cat((query_indices[:1] - key_indices[1:].flip(0), query_indices - key_indices[:1]))
        return self.bucket_indices(distances).unsqueeze(0)

    def sequence_bias(self, buckets, queries, keys):
        diagonals = self.embed_buckets(buckets).transpose(1, 2).contiguous()
        if not queries or not keys:
            return diagonals.reshape(*diagonals.shape[:2], queries, keys)
        # Each overlapping window gives one row in reverse key order. Select
        # directly from the view so SDPA gets a contiguous key dimension.
        rows = diagonals.unfold(-1, keys, 1)
        reverse = torch.arange(keys - 1, -1, -1, device=rows.device)
        return rows.index_select(-1, reverse)

    def embed_distances(self, distance):
        return self.embed_buckets(self.bucket_indices(distance))

    def embed_buckets(self, indices):
        return super().forward(indices)

    def bucket_indices(self, distance):
        bins = self.num_embeddings
        if self.bidirectional:
            bins //= 2
            sign_offset = (distance < 0).long() * bins
            distance = distance.abs()
        else:
            sign_offset = 0
            distance = distance.clamp_min(0)
        exact = bins // 2
        logarithmic = torch.log(distance.clamp_min(exact).float() / exact)
        scaled = (logarithmic / math.log(self.max_distance / exact) * (bins - exact)).long()
        large = (exact + scaled).clamp_max(bins - 1)
        return sign_offset + torch.where(distance < exact, distance, large)


class T5Attn(nn.Module):
    def __init__(self, config, layer_idx, *, cross=False, relative=False, attention_dropout=None, scaling=1.0):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_causal = config.is_causal and not cross
        self.cross = cross
        self.attention_dropout = config.dropout if attention_dropout is None else attention_dropout
        self.scaling = scaling
        self.kv_groups = 1
        self.attn_heads = config.attn_heads
        self.head_dim = config.attention_head_dim
        inner = self.attn_heads * self.head_dim
        self.q = nn.Linear(config.hidden_size, inner, bias=False)
        self.k = nn.Linear(config.hidden_size, inner, bias=False)
        self.v = nn.Linear(config.hidden_size, inner, bias=False)
        self.out = nn.Linear(inner, config.hidden_size, bias=False)
        self.relative_attn_bias = T5RelativeAttnBias(config) if relative else None

    def forward(self, hidden_states, attention_mask=None, relative_bias=None, memory=None, cache=None, *,
                relative_buckets=None, **kwargs):
        def split(projected):
            return projected.unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2)

        query = split(self.q(hidden_states))
        bank = None
        if cache is not None:
            bank = cache.cross_attention_cache if self.cross else cache.self_attention_cache

        if self.cross and cache is not None and cache.is_updated.get(self.layer_idx, False):
            entry = bank.layers[self.layer_idx]
            key, value = entry.keys, entry.values
        else:
            source = memory if self.cross else hidden_states
            key, value = split(self.k(source)), split(self.v(source))
            if bank is not None:
                key, value = bank.update(key, value, self.layer_idx)
                if self.cross:
                    cache.is_updated[self.layer_idx] = True

        if relative_buckets is not None:
            table = self.relative_attn_bias
            relative_bias = table.sequence_bias(
                relative_buckets.to(table.weight.device), query.size(-2), key.size(-2),
            )
        if relative_bias is not None:
            attention_mask = create_position_bias_mask(relative_bias.to(query), attention_mask, False, query, key)
        elif attention_mask is not None and attention_mask.dtype == torch.bool:
            attention_mask = create_position_bias_mask(query.new_zeros(()), attention_mask, False, query, key)
        if not self.is_causal:
            # Decoder defaults must not restrict the vision encoder or cross-attention.
            kwargs["is_causal"] = False
        attend = self.config.attention_plan.kernel or softcapped_eager_attn
        context, weights = attend(
            self, query, key, value, attention_mask, scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0, **kwargs,
        )
        return self.out(context.flatten(-2)), weights


class T5MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.gate = (
            nn.Linear(config.hidden_size, config.intermediate_size, bias=False) if config.gated_mlp else None
        )
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.activation = ACT2FN[config.activation_function]
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden_states):
        if self.gate is None:
            inner = self.activation(self.up(hidden_states))
        else:
            inner = self.activation(self.gate(hidden_states)) * self.up(hidden_states)
        return self.down(self.dropout(inner))


class T5Layer(GradientCheckpointingLayer):
    _self_attn_class = T5Attn

    def __init__(self, config, index):
        super().__init__()
        self.self_attn = self._self_attn_class(config, index, relative=index == 0 or config.relative_attention_per_layer)
        self.input_layernorm = RMSNorm(config.hidden_size, config.layer_norm_epsilon)
        self.cross_attn = None
        if config.is_causal:
            self.cross_attn = T5Attn(config, index, cross=True)
            self.cross_attn_layer_norm = RMSNorm(config.hidden_size, config.layer_norm_epsilon)
        self.pre_mlp_layernorm = RMSNorm(config.hidden_size, config.layer_norm_epsilon)
        self.mlp = self._build_mlp(config, index)
        self.dropout = nn.Dropout(config.dropout)

    def _build_mlp(self, config, index):
        return T5MLP(config)

    def _add_residual(self, hidden, update):
        hidden = hidden + self.dropout(update)
        if hidden.dtype == torch.float16:
            # Leave headroom after saturation so the next residual starts below the FP16 limit.
            maximum = torch.finfo(hidden.dtype).max
            limit = maximum - hidden.isinf().any().to(hidden.dtype) * 1000
            hidden = hidden.clamp(min=-limit, max=limit)
        return hidden

    def forward(self, hidden_states, attention_mask=None, relative_bias=None, memory=None, memory_mask=None,
                cache=None, *, relative_buckets=None, **kwargs):
        update, _ = self.self_attn(self.input_layernorm(hidden_states), attention_mask=attention_mask,
                                   relative_bias=relative_bias, relative_buckets=relative_buckets, cache=cache, **kwargs)
        hidden = self._add_residual(hidden_states, update)
        if self.cross_attn is not None and memory is not None:
            update, _ = self.cross_attn(self.cross_attn_layer_norm(hidden), attention_mask=memory_mask,
                                        memory=memory, cache=cache, **kwargs)
            hidden = self._add_residual(hidden, update)
        return self._add_residual(hidden, self.mlp(self.pre_mlp_layernorm(hidden)))


class T5ModelBase(TypedModelBase):
    attn_features = SDPA
    no_split_modules = ["T5Layer"]

    def _init_weights(self, module):
        factor = self.config.initializer_factor
        if isinstance(module, RMSNorm):
            init.constant_(module.weight, factor)
        elif isinstance(module, T5RelativeAttnBias):
            init.normal_(module.weight, std=factor * self.config.hidden_size ** -0.5)
        elif isinstance(module, nn.Embedding):
            init.normal_(module.weight, std=factor)
        elif isinstance(module, nn.Linear):
            std = factor if module is getattr(self, "lm_head", None) else factor * module.in_features ** -0.5
            init.normal_(module.weight, std=std)
        elif isinstance(module, T5Attn):
            init.normal_(module.q.weight, std=factor * (module.q.in_features * module.head_dim) ** -0.5)
        else:
            super()._init_weights(module)


class T5Stack(T5ModelBase):
    config_class = T5StackConfig
    supports_gradient_checkpointing = True
    _layer_class = T5Layer
    _can_record_outputs = {
        "hidden_states": T5Layer,
        "attentions": OutputRecorder(T5Attn, index=1, layer_name="self_attn"),
        "cross_attentions": OutputRecorder(T5Attn, index=1, layer_name="cross_attn"),
    }

    def __init__(self, config):
        super().__init__(config)
        self.layers = nn.ModuleList(self._layer_class(config, index) for index in range(config.layers_hidden))
        self.norm = RMSNorm(config.hidden_size, config.layer_norm_epsilon)
        self.dropout = nn.Dropout(config.dropout)

    def run_layers(self, hidden, attention_mask, self_cache=None, **kwargs):
        length = hidden.shape[1]
        seen = 0 if self_cache is None else self_cache.get_seq_length()
        key_length, key_start = (length, 0) if self_cache is None else self_cache.get_mask_sizes(length, 0)
        table = self.layers[0].self_attn.relative_attn_bias
        per_layer = self.config.relative_attention_per_layer
        device = hidden.device if per_layer else table.weight.device
        query_indices = torch.arange(length, device=device) + seen
        key_indices = torch.arange(key_length, device=device) + key_start
        if per_layer:
            # Replay carries the geometry. Each layer must look up its own learned bias.
            position = {"relative_buckets": table.sequence_buckets(query_indices, key_indices)}
        else:
            position = {"relative_bias": table(query_indices, key_indices, consecutive=True).to(hidden)}
        hidden = self.dropout(hidden)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=attention_mask, **position, **kwargs)
        return self.dropout(self.norm(hidden))


class T5Encoder(T5Stack):
    encoder_inputs = EncoderInputTraits("input_ids", ("attention_mask", "inputs_embeds"))

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size)
        self.post_init()

    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply one T5 encoder input representation")
        hidden = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        mask = self._prepare_attn_mask(hidden, attention_mask)
        return BaseModelOutput(last_hidden_state=self.run_layers(hidden, mask, **kwargs))

    def _prepare_attn_mask(self, hidden, attention_mask):
        return create_bidirectional_padding_mask(self.config, hidden, attention_mask)


class T5Decoder(T5Stack):
    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    @capture_outputs
    def forward(self, inputs_embeds, attention_mask=None, memory=None, memory_attention_mask=None,
                cache=None, use_cache=None, **kwargs):
        if cache is None and use_cache:
            cache = EncoderDecoderCache(DynamicCache(config=self.config), DynamicCache())
        self_cache = None if cache is None else cache.self_attention_cache
        mask = create_causal_mask(self.config, inputs_embeds, attention_mask, self_cache, allow_is_causal_skip=False)
        memory_mask = create_bidirectional_padding_mask(
            self.config, inputs_embeds, memory_attention_mask, encoder_hidden_states=memory,
        )
        hidden = self.run_layers(
            inputs_embeds, mask, self_cache, cache=cache, memory=memory, memory_mask=memory_mask, **kwargs,
        )
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=hidden, cache=cache)


class T5EncoderBase(T5ModelBase):
    config_class = T5Config
    supports_gradient_checkpointing = True
    _encoder_class = T5Encoder

    def __init__(self, config):
        super().__init__(config)
        config.encoder.resolved_attn = config.resolved_attn
        self.encoder = self._encoder_class(config.encoder)

    def get_input_embeddings(self):
        return self.encoder.token_embedding

    def set_input_embeddings(self, embeddings):
        self.encoder.token_embedding = embeddings


class T5EncoderModel(T5EncoderBase):
    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, inputs_embeds=None, **kwargs):
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, **kwargs)


class T5EncoderDecoder(T5EncoderBase):
    _decoder_class = T5Decoder
    # Original T5 archives include a cross-attention table the released text-to-text head never reads.
    _keys_to_ignore_on_load_unexpected = [
        r"^decoder\.(?:block\.0\.layer\.1\.EncDecAttention|layers\.0\.cross_attn)\.relative_(?:attention|attn)_bias\.weight$",
    ]

    def __init__(self, config):
        super().__init__(config)
        config.decoder.resolved_attn = config.resolved_attn
        self.decoder = self._decoder_class(config.decoder)

    def prepare_decoder_input_ids_from_labels(self, labels):
        return shift_tokens_right(labels, self.config.pad_token_id, self.config.decoder_start_token_id)

    def _decode(self, input_ids=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, inputs_embeds=None, decoder_inputs_embeds=None, labels=None,
                use_cache=None, **kwargs):
        if decoder_inputs_embeds is None:
            if decoder_input_ids is None and labels is not None:
                decoder_input_ids = self.prepare_decoder_input_ids_from_labels(labels)
            if decoder_input_ids is None:
                raise ValueError("T5 requires decoder tokens, embeddings or target labels")
            decoder_inputs_embeds = self.encoder.token_embedding(decoder_input_ids)
        elif decoder_input_ids is not None:
            raise ValueError("Supply one T5 decoder input representation")
        if encoder_outputs is None:
            encoder_outputs = self.encoder(input_ids, attention_mask, inputs_embeds, **kwargs)
        elif isinstance(encoder_outputs, (tuple, list)):
            encoder_outputs = BaseModelOutput(*encoder_outputs)
        decoded = self.decoder(
            decoder_inputs_embeds, decoder_attention_mask, memory=encoder_outputs.last_hidden_state,
            memory_attention_mask=attention_mask, cache=cache, use_cache=use_cache, **kwargs,
        )
        return encoder_outputs, decoded


class T5Model(T5EncoderDecoder):
    def __init__(self, config):
        super().__init__(config)
        self.post_init()

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_ids=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, inputs_embeds=None, decoder_inputs_embeds=None,
                use_cache=None, **kwargs):
        encoded, decoded = self._decode(
            input_ids, attention_mask, decoder_input_ids, decoder_attention_mask, encoder_outputs,
            cache, inputs_embeds, decoder_inputs_embeds, use_cache=use_cache, **kwargs,
        )
        return Seq2SeqModelOutput(
            last_hidden_state=decoded.last_hidden_state, cache=decoded.cache, decoder_hidden_states=decoded.hidden_states,
            decoder_attentions=decoded.attentions, cross_attentions=decoded.cross_attentions,
            encoder_last_hidden_state=encoded.last_hidden_state, encoder_hidden_states=encoded.hidden_states,
            encoder_attentions=encoded.attentions,
        )


class T5ForConditionalGeneration(T5EncoderDecoder, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "encoder.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    def _use_scaled_head(self):
        return self.config.scale_decoder_outputs

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_ids=None, attention_mask=None, decoder_input_ids=None, decoder_attention_mask=None,
                encoder_outputs=None, cache=None, inputs_embeds=None, decoder_inputs_embeds=None, labels=None,
                use_cache=None, logits_to_keep=0, **kwargs):
        encoder_outputs, decoded = self._decode(
            input_ids, attention_mask, decoder_input_ids, decoder_attention_mask, encoder_outputs,
            cache, inputs_embeds, decoder_inputs_embeds, labels, use_cache, **kwargs,
        )
        hidden = decoded.last_hidden_state
        if self._use_scaled_head():
            hidden = hidden * self.config.hidden_size ** -0.5
        logits, loss = seq2seq_logits_and_loss(self.lm_head, hidden, labels, logits_to_keep)
        return Seq2SeqLMOutput(
            loss=loss, logits=logits, cache=decoded.cache, decoder_hidden_states=decoded.hidden_states,
            decoder_attentions=decoded.attentions, cross_attentions=decoded.cross_attentions,
            encoder_last_hidden_state=encoder_outputs.last_hidden_state, encoder_hidden_states=encoder_outputs.hidden_states,
            encoder_attentions=encoder_outputs.attentions,
        )


class MT5ForConditionalGeneration(T5ForConditionalGeneration):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    config_class = MT5Config

    def _use_scaled_head(self):
        return False


class UMT5ForConditionalGeneration(T5ForConditionalGeneration):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    config_class = UMT5Config
