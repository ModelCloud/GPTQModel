# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import GenerationMixin
from transformers.cache_utils import DynamicCache, EncoderDecoderCache
from transformers.masking_utils import create_bidirectional_mask, create_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions, CausalLMOutputWithCrossAttentions
from transformers.modeling_utils import slice_logits_to_keep
from transformers.utils import can_return_tuple
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from gptqmodel_torch.activations import ACT2FN

from ..configuration import ModelingConfig
from ..native.auto import NativePreTrainedModel
from ..native.bart.modeling_bart import BartAttention, BartScaledWordEmbedding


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


class XGLMDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, idx, *, ffn_dim=None, cross_attention=None, bias=True):
        super().__init__()
        width = config.d_model
        options = {"embed_dim": width, "num_heads": config.attention_heads, "dropout": config.attention_dropout,
                       "is_decoder": True, "bias": bias, "config": config, "layer_idx": idx}
        self.self_attn = BartAttention(**options, is_causal=True)
        self.self_attn_layer_norm = nn.LayerNorm(width)
        if cross_attention is None:
            cross_attention = config.add_cross_attention
        if cross_attention:
            self.encoder_attn = BartAttention(**options)
            self.encoder_attn_layer_norm = nn.LayerNorm(width)
        ffn_dim = config.ffn_dim if ffn_dim is None else ffn_dim
        self.fc1 = nn.Linear(width, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, width)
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
            delta, _ = self.encoder_attn(self.encoder_attn_layer_norm(hidden_states),
                                         key_value_states=encoder_hidden_states, attention_mask=encoder_attention_mask,
                                         cache=cache, **kwargs)
            hidden_states = hidden_states + self.dropout(delta)
        ff = self.activation(self.fc1(self.final_layernorm(hidden_states)))
        return hidden_states + self.dropout(self.fc2(self.activation_dropout(ff)))


class XGLMPreTrainedModel(NativePreTrainedModel):
    config_class = XGLMConfig
    base_model_prefix = "model"
    _no_split_modules = ["XGLMDecoderLayer"]
    _supports_sdpa = True
    supports_gradient_checkpointing = True
    _can_record_outputs = {
        "hidden_states": XGLMDecoderLayer,
        "attentions": OutputRecorder(BartAttention, index=1, layer_name="self_attn"),
        "cross_attentions": OutputRecorder(BartAttention, index=1, layer_name="encoder_attn"),
    }


class XGLMModel(XGLMPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        scale = math.sqrt(config.d_model) if config.scale_embedding else 1.0
        self.token_embedding = BartScaledWordEmbedding(config.vocab, config.d_model, config.pad_token_id, scale)
        self.layers = nn.ModuleList(XGLMDecoderLayer(config, idx) for idx in range(config.layers_hidden))
        self.layer_norm = nn.LayerNorm(config.d_model)
        self.gradient_checkpointing = False
        self.post_init()

    def position_embedding(self, positions, dtype):
        width = self.config.d_model
        half = width // 2
        frequencies = torch.arange(half, device=positions.device, dtype=torch.float32)
        frequencies = (frequencies * (-math.log(10000) / (half - 1))).exp()
        indices = positions + 2
        phases = indices.unsqueeze(-1).float() * frequencies
        result = torch.cat((phases.sin(), phases.cos()), dim=-1)
        result = result.masked_fill((indices == self.config.pad_token_id).unsqueeze(-1), 0)
        return F.pad(result, (0, width % 2)).to(dtype=dtype)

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
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device)[None] + offset
        hidden = inputs_embeds + self.position_embedding(position_ids, inputs_embeds.dtype)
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


class XGLMForCausalLM(XGLMPreTrainedModel, GenerationMixin):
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
