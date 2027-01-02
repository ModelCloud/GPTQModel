# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import math

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..configuration import ModelingConfig
from ..native.auto import NativeModelBase
from ..native.bart.modeling_bart import BartScaledWordEmbedding, PreScaledBartAttn
from ..runtime import (
    BaseModelOutputWithPastAndCrossAttentions,
    CausalLMOutputWithCrossAttentions,
    DynamicCache,
    EncoderDecoderCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    OutputRecorder,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_mask,
    create_causal_mask,
    merge_with_config_defaults,
    slice_logits_to_keep,
)


class XGLMConfig(ModelingConfig):
    model_type = "xglm"
    attribute_map = {"hidden_size": "d_model", "num_attention_heads": "attention_heads",
                     "num_hidden_layers": "num_layers"}
    vocab_size: int = 256008
    max_position_embeddings: int = 2048
    d_model: int = 1024
    ffn_dim: int = 4096
    num_layers: int = 24
    attention_heads: int = 16
    activation_function: str = "gelu"
    dropout: float = 0.1
    attention_dropout: float = 0.1
    activation_dropout: float = 0.0
    layerdrop: float = 0.0
    init_std: float = 0.02
    scale_embedding: bool = True
    use_cache: bool = True
    add_cross_attention: bool = False
    tie_word_embeddings: bool = True
    decoder_start_token_id: int = 2
    pad_token_id: int = 1
    bos_token_id: int = 0
    eos_token_id: int | list[int] = 2


class XGLMSinusoidalPositionalEmbedding(nn.Module):
    """Cached sinusoidal position table matching the reference initialization."""

    offset = 2

    def __init__(self, num_positions, embedding_dim, padding_idx=None):
        super().__init__()
        self.num_positions = num_positions
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.register_buffer(
            "weights",
            self.get_embedding(num_positions + self.offset, embedding_dim, padding_idx),
            persistent=False,
        )

    def make_weights(self, num_embeddings, embedding_dim, padding_idx=None):
        weights = self.get_embedding(num_embeddings, embedding_dim, padding_idx)
        if hasattr(self, "weights"):
            weights = weights.to(dtype=self.weights.dtype, device=self.weights.device)
        self.register_buffer("weights", weights, persistent=False)

    @staticmethod
    def get_embedding(num_embeddings, embedding_dim, padding_idx=None):
        half_dim = embedding_dim // 2
        exponent = math.log(10000) / (half_dim - 1)
        frequencies = torch.exp(torch.arange(half_dim, dtype=torch.int64).float() * -exponent)
        positions = torch.arange(num_embeddings, dtype=torch.int64).float().unsqueeze(1)
        embeddings = positions * frequencies.unsqueeze(0)
        embeddings = torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=1).view(num_embeddings, -1)
        if embedding_dim % 2 == 1:
            embeddings = torch.cat([embeddings, torch.zeros(num_embeddings, 1)], dim=1)
        if padding_idx is not None:
            embeddings[padding_idx, :] = 0
        return embeddings.to(torch.get_default_dtype())

    def forward(self, position_ids, cache_length=0):
        batch, sequence = position_ids.size()
        positions = position_ids + self.offset
        max_position = 2 + sequence + cache_length
        if max_position > self.weights.size(0):
            self.make_weights(max_position, self.embedding_dim, self.padding_idx)
        return self.weights.index_select(0, positions.view(-1)).view(batch, sequence, -1).detach()


class XGLMAttn(PreScaledBartAttn):
    pass


class XGLMDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, idx, *, ffn_dim=None, cross_attention=None, bias=True, attn_cls=None):
        super().__init__()
        attn_cls = XGLMAttn if attn_cls is None else attn_cls
        width = config.d_model
        options = {"embed_dim": width, "num_heads": config.attn_heads, "dropout": config.attention_dropout,
                       "is_decoder": True, "bias": bias, "config": config, "layer_idx": idx}
        self.self_attn = attn_cls(**options, is_causal=True)
        self.self_attn_layer_norm = nn.LayerNorm(width)
        if cross_attention is None:
            cross_attention = config.add_cross_attention
        if cross_attention:
            self.cross_attn = attn_cls(**options)
            self.cross_attn_layer_norm = nn.LayerNorm(width)
        ffn_dim = config.ffn_dim if ffn_dim is None else ffn_dim
        self.up = nn.Linear(width, ffn_dim)
        self.down = nn.Linear(ffn_dim, width)
        self.final_layernorm = nn.LayerNorm(width)
        self.activation = ACT2FN[config.activation_function]
        self.activation_dropout = nn.Dropout(config.activation_dropout)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden_states, attention_mask=None, encoder_hidden_states=None,
                encoder_attention_mask=None, cache=None, **kwargs):
        delta, _ = self.self_attn(self.self_attn_layer_norm(hidden_states), attention_mask=attention_mask,
                                  cache=cache, **kwargs)
        hidden_states = hidden_states + self.dropout(delta)
        if encoder_hidden_states is not None:
            delta, _ = self.cross_attn(self.cross_attn_layer_norm(hidden_states),
                                         key_value_states=encoder_hidden_states, attention_mask=encoder_attention_mask,
                                         cache=cache, **kwargs)
            hidden_states = hidden_states + self.dropout(delta)
        ff = self.activation(self.up(self.final_layernorm(hidden_states)))
        return hidden_states + self.dropout(self.down(self.activation_dropout(ff)))


class XGLMModelBase(NativeModelBase):
    config_class = XGLMConfig
    base_model_prefix = "model"
    no_split_modules = ["XGLMDecoderLayer"]
    attn_features = SDPA
    supports_gradient_checkpointing = True
    _can_record_outputs = {
        "hidden_states": XGLMDecoderLayer,
        "attentions": OutputRecorder(XGLMAttn, index=1, layer_name="self_attn"),
        "cross_attentions": OutputRecorder(XGLMAttn, index=1, layer_name="cross_attn"),
    }


class XGLMModel(XGLMModelBase):
    def __init__(self, config):
        super().__init__(config)
        scale = math.sqrt(config.d_model) if config.scale_embedding else 1.0
        self.token_embedding = BartScaledWordEmbedding(config.vocab, config.d_model, config.pad_token_id, scale)
        self.embed_positions = XGLMSinusoidalPositionalEmbedding(
            config.max_position_embeddings, config.d_model, config.pad_token_id
        )
        self.layers = nn.ModuleList(XGLMDecoderLayer(config, idx) for idx in range(config.layers_hidden))
        self.layer_norm = nn.LayerNorm(config.d_model)
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, encoder_hidden_states=None,
                encoder_attention_mask=None, cache=None, inputs_embeds=None, use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
            if self.config.add_cross_attention:
                cache = EncoderDecoderCache(cache, DynamicCache(config=self.config))
        cache_length = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = torch.arange(
                cache_length,
                inputs_embeds.shape[1] + cache_length,
                dtype=torch.long,
                device=inputs_embeds.device,
            ).unsqueeze(0)
        hidden = inputs_embeds + self.embed_positions(position_ids, cache_length).to(inputs_embeds.device)
        hidden = F.dropout(hidden, self.config.dropout, self.training)
        mask = create_causal_mask(config=self.config, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                                  cache=cache)
        cross_mask = None
        if encoder_hidden_states is not None:
            cross_mask = create_bidirectional_mask(config=self.config, inputs_embeds=inputs_embeds,
                                                   attention_mask=encoder_attention_mask,
                                                   encoder_hidden_states=encoder_hidden_states)
        for layer in self.layers:
            if self.training and self.config.layerdrop and torch.rand((), device=hidden.device) < self.config.layerdrop:
                continue
            hidden = layer(hidden, attention_mask=mask, encoder_hidden_states=encoder_hidden_states,
                           encoder_attention_mask=cross_mask, cache=cache, **kwargs)
        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=self.layer_norm(hidden), cache=cache)


class XGLMForCausalLM(XGLMModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = XGLMModel(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab, bias=False)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, encoder_hidden_states=None,
                encoder_attention_mask=None, cache=None, inputs_embeds=None, labels=None, use_cache=None,
                logits_to_keep=0, **kwargs):
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                             encoder_hidden_states=encoder_hidden_states, encoder_attention_mask=encoder_attention_mask,
                             cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
        logits = self.lm_head(slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep))
        loss = None if labels is None else self.loss_function(logits=logits, labels=labels,
                                                              vocab_size=self.config.vocab, **kwargs)
        return CausalLMOutputWithCrossAttentions(loss=loss, logits=logits, cache=outputs.cache,
                                                 hidden_states=outputs.hidden_states, attentions=outputs.attentions,
                                                 cross_attentions=outputs.cross_attentions)
