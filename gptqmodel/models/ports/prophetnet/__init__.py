# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ProphetNet's causal decoder with content and future-token prediction streams."""
import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from transformers import GenerationMixin, PreTrainedConfig
from transformers.cache_utils import Cache, DynamicCache, EncoderDecoderCache
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.utils import ModelOutput, can_return_tuple

from gptqmodel_torch.activations import ACT2FN

from ..native.auto import NativePreTrainedModel


class ProphetNetConfig(PreTrainedConfig):
    model_type = "prophetnet"
    attribute_map = {"num_attention_heads": "num_decoder_attention_heads", "num_hidden_layers": "num_decoder_layers"}
    vocab_size: int = 30522
    hidden_size: int = 1024
    num_decoder_layers: int = 12
    num_decoder_attention_heads: int = 16
    decoder_ffn_dim: int = 4096
    activation_function: str = "gelu"
    dropout: float = 0.1
    attention_dropout: float = 0.1
    activation_dropout: float = 0.1
    max_position_embeddings: int = 512
    ngram: int = 2
    num_buckets: int = 32
    relative_max_distance: int = 128
    init_std: float = 0.02
    eps: float = 0.0
    disable_ngram_loss: bool = False
    use_cache: bool = True
    is_decoder: bool = False
    is_encoder_decoder: bool = True
    add_cross_attention: bool = True
    tie_word_embeddings: bool = True
    pad_token_id: int = 0
    decoder_start_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int | list[int] = 2


@dataclass
class ProphetNetDecoderLMOutput(ModelOutput):
    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    logits_ngram: torch.Tensor | None = None
    cache: Cache | None = None
    hidden_states: tuple | None = None
    hidden_states_ngram: tuple | None = None
    attentions: tuple | None = None
    ngram_attentions: tuple | None = None
    cross_attentions: tuple | None = None


class _Attention(nn.Module):
    def __init__(self, config, idx):
        super().__init__()
        width = config.hidden_size
        self.heads = config.num_decoder_attention_heads
        self.head_dim = width // self.heads
        self.layer_idx = idx
        self.query_proj = nn.Linear(width, width)
        self.key_proj = nn.Linear(width, width)
        self.value_proj = nn.Linear(width, width)
        self.out_proj = nn.Linear(width, width)
        self.attention_dropout = nn.Dropout(config.attention_dropout)

    def split(self, features):
        return features.unflatten(-1, (self.heads, self.head_dim)).transpose(-3, -2)

    def attend(self, scores, values, mask):
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(scores.dtype)
        hidden = self.attention_dropout(weights) @ values
        return hidden.transpose(-3, -2).flatten(-2), weights

    def forward(self, hidden, encoder_hidden_states, encoder_attention_mask, cache=None):
        q = self.split(self.query_proj(hidden)) * self.head_dim**-0.5
        store = getattr(cache, "cross_attention_cache", None)
        if store is not None and cache.is_updated.get(self.layer_idx, False):
            layer = store.layers[self.layer_idx]
            k, v = layer.keys, layer.values
        else:
            k = self.split(self.key_proj(encoder_hidden_states))
            v = self.split(self.value_proj(encoder_hidden_states))
            if store is not None:
                k, v = store.update(k, v, self.layer_idx)
                cache.is_updated[self.layer_idx] = True
        outputs, weights = self.attend(q @ k.transpose(-2, -1), v, encoder_attention_mask)
        return self.out_proj(outputs), weights


class _FutureAttention(_Attention):
    def __init__(self, config, idx):
        super().__init__(config, idx)
        self.ngram = config.ngram
        self.num_buckets = config.num_buckets
        self.max_distance = config.relative_max_distance
        self.relative_pos_embeddings = nn.Linear(config.hidden_size, self.num_buckets * self.heads)

    def relative_scores(self, hidden, distances):
        exact = self.num_buckets // 2
        distances = distances.clamp_min(0)
        large = exact + (self.num_buckets - exact) * (distances.clamp_min(exact) / exact).log() / math.log(self.max_distance / exact)
        indices = torch.where(distances < exact, distances, large.to(torch.long).clamp_max(self.num_buckets - 1))
        raw = self.relative_pos_embeddings(hidden).unflatten(-1, (self.num_buckets, self.heads))
        if hidden.ndim == 4:
            batch, streams, length, _ = hidden.shape
            # The checkpoint orders predictive bias rows by token, then by stream and head.
            bias = raw.permute(0, 2, 1, 4, 3).reshape(batch, streams, self.heads, length, self.num_buckets)
        else:
            bias = raw.movedim(-1, -3)
        return bias.gather(-1, indices.expand(*bias.shape[:-1], -1))

    def forward(self, hidden, attention_mask, cache):
        batch, _, width = hidden.shape
        blocks = self.ngram + 1
        streams = hidden.reshape(batch, blocks, -1, width)
        q = self.split(self.query_proj(streams)) * self.head_dim**-0.5
        k = self.split(self.key_proj(streams))
        v = self.split(self.value_proj(streams))
        content_k, content_v = k[:, 0], v[:, 0]
        if cache is not None:
            content_k, content_v = cache.update(content_k, content_v, self.layer_idx)
        length = streams.size(2)
        keys = content_k.size(-2)
        past = keys - length
        query_pos = torch.arange(past, keys, device=hidden.device)[:, None]
        key_pos = torch.arange(keys, device=hidden.device)[None]
        dist = query_pos - key_pos
        content_scores = (q[:, 0] @ content_k.transpose(-2, -1)) + self.relative_scores(streams[:, 0], dist)
        valid = torch.ones((batch, keys), device=hidden.device, dtype=torch.bool)
        if attention_mask is not None and not past:
            valid = attention_mask.bool()
        main, weights = self.attend(content_scores, content_v, (dist >= 0) & valid[:, None, None, :])
        future_k = torch.cat((content_k[:, None].expand(-1, self.ngram, -1, -1, -1), k[:, 1:]), -2)
        future_v = torch.cat((content_v[:, None].expand(-1, self.ngram, -1, -1, -1), v[:, 1:]), -2)
        relative = torch.cat((dist + 1, (query_pos - query_pos.T) - 1), -1)
        scores = (q[:, 1:] @ future_k.transpose(-2, -1)) + self.relative_scores(streams[:, 1:], relative)
        stream_idx = torch.arange(self.ngram, device=hidden.device)[:, None, None]
        history = (dist >= stream_idx) | (key_pos == 0)
        if past:
            history = torch.ones_like(history)
        own = torch.eye(length, device=hidden.device, dtype=torch.bool).expand(self.ngram, -1, -1)
        allowed = torch.cat((history[None] & valid[:, None, None, :],
                             own[None].expand(batch, -1, -1, -1)), -1)
        predicted, predict_weights = self.attend(scores, future_v, allowed.unsqueeze(2))
        merged = torch.cat([main[:, None], predicted], dim=1).flatten(1, 2)
        return self.out_proj(merged), weights, predict_weights


class _FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.intermediate = nn.Linear(config.hidden_size, config.decoder_ffn_dim)
        self.output = nn.Linear(config.decoder_ffn_dim, config.hidden_size)
        self.activation = ACT2FN[config.activation_function]
        self.dropout = nn.Dropout(config.activation_dropout)

    def forward(self, hidden):
        return self.output(self.dropout(self.activation(self.intermediate(hidden))))


class ProphetNetDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, idx):
        super().__init__()
        self.self_attn = _FutureAttention(config, idx)
        self.self_attn_layer_norm = nn.LayerNorm(config.hidden_size)
        if config.add_cross_attention:
            self.cross_attn = _Attention(config, idx)
            self.cross_attn_layer_norm = nn.LayerNorm(config.hidden_size)
        self.feed_forward = _FeedForward(config)
        self.feed_forward_layer_norm = nn.LayerNorm(config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None, cache=None,
                output_attentions=False, use_cache=None, **kwargs):
        delta, weights, future_weights = self.self_attn(hidden, attention_mask, getattr(cache, "self_attention_cache", cache))
        hidden = self.self_attn_layer_norm(hidden + self.dropout(delta))
        cross_weights = None
        if encoder_hidden_states is not None:
            delta, cross_weights = self.cross_attn(hidden, encoder_hidden_states, encoder_attention_mask, cache)
            hidden = self.cross_attn_layer_norm(hidden + self.dropout(delta))
        hidden = self.feed_forward_layer_norm(hidden + self.dropout(self.feed_forward(hidden)))
        return (hidden, weights, future_weights, cross_weights) if output_attentions else hidden


class _Decoder(nn.Module):
    def __init__(self, config, tokens):
        super().__init__()
        self.word_embeddings = tokens
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size, config.pad_token_id)
        self.ngram_embeddings = nn.Embedding(config.ngram, config.hidden_size)
        self.layers = nn.ModuleList(ProphetNetDecoderLayer(config, idx) for idx in range(config.num_decoder_layers))
        self.embeddings_layer_norm = nn.LayerNorm(config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)

    def embed(self, tokens, past):
        positions = torch.arange(tokens.size(1), device=tokens.device) + past + self.position_embeddings.padding_idx + 1
        main = tokens + self.position_embeddings(positions)
        stream = self.ngram_embeddings.weight.roll(1, dims=0)
        future = self.position_embeddings(positions + 1)[None] + stream[:, None]
        return self.dropout(self.embeddings_layer_norm(torch.cat((main, future.flatten(0, 1).expand(tokens.size(0), -1, -1)), dim=1)))


class ProphetNetForCausalLM(NativePreTrainedModel, GenerationMixin):
    config_class = ProphetNetConfig
    base_model_prefix = "prophetnet"
    _no_split_modules = ["ProphetNetDecoderLayer"]
    _tied_weights_keys = {"lm_head.weight": "prophetnet.word_embeddings.weight",
                          "prophetnet.decoder.word_embeddings.weight": "prophetnet.word_embeddings.weight"}

    def __init__(self, config):
        config.is_encoder_decoder = False
        config.is_decoder = True
        super().__init__(config)
        self.prophetnet = nn.Module()
        self.prophetnet.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.prophetnet.decoder = _Decoder(config, self.prophetnet.word_embeddings)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.prophetnet.word_embeddings

    def set_input_embeddings(self, value):
        self.prophetnet.word_embeddings = value
        self.prophetnet.decoder.word_embeddings = value

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None,
                cache=None, inputs_embeds=None, labels=None, use_cache=None, output_attentions=None,
                output_hidden_states=None, **kwargs):
        if (inputs_embeds is None) == (input_ids is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        if use_cache is None:
            use_cache = self.config.use_cache
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
            if encoder_hidden_states is not None:
                cache = EncoderDecoderCache(cache, DynamicCache(config=self.config))
        past = cache.get_seq_length() if cache is not None else 0
        decoder = self.prophetnet.decoder
        hidden = decoder.embed(inputs_embeds, past)
        length = inputs_embeds.size(1)
        if encoder_hidden_states is not None:
            if encoder_attention_mask is None:
                encoder_attention_mask = torch.ones(encoder_hidden_states.shape[:2], device=hidden.device)
            encoder_attention_mask = encoder_attention_mask[:, None, None].bool()
        states, future_states, attention, future_attention, cross = [], [], [], [], []
        record = self.config.output_hidden_states if output_hidden_states is None else output_hidden_states
        attend = self.config.output_attentions if output_attentions is None else output_attentions
        for layer in decoder.layers:
            if record:
                states.append(hidden[:, :length])
                future_states.append(hidden[:, length:])
            hidden = layer(hidden, attention_mask=attention_mask, encoder_hidden_states=encoder_hidden_states,
                           encoder_attention_mask=encoder_attention_mask, cache=cache, output_attentions=attend)
            if attend:
                hidden, a, f, c = hidden
                attention.append(a)
                future_attention.append(f)
                cross.append(c)
        if record:
            states.append(hidden[:, :length])
            future_states.append(hidden[:, length:])
        logits = self.lm_head(hidden[:, length:].unflatten(1, (self.config.ngram, length)))
        loss = None
        if labels is not None:
            scores = logits[:, :1] if self.config.disable_ngram_loss else logits
            loss = F.cross_entropy(scores.flatten(0, 2), labels[:, None].expand(scores.shape[:3]).reshape(-1),
                                   label_smoothing=self.config.eps)
        return ProphetNetDecoderLMOutput(loss=loss, logits=logits[:, 0], logits_ngram=logits[:, 1:] if self.config.ngram > 1 else None,
                                         cache=cache, hidden_states=tuple(states) if record else None,
                                         hidden_states_ngram=tuple(future_states) if record else None,
                                         attentions=tuple(attention) if attend else None,
                                         ngram_attentions=tuple(future_attention) if attend else None,
                                         cross_attentions=tuple(cross) if attend and self.config.add_cross_attention else None)
