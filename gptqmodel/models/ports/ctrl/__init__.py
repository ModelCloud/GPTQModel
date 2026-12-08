# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Conditional Transformer Language Model with sinusoidal position encoding."""
import torch
from torch import nn
from transformers.configuration_utils import PreTrainedConfig
from transformers.generation import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from ..absolute_decoder import AbsoluteDecoder
from ..native.gpt2.modeling_gpt2 import GPT2LMHeadModel, GPT2PreTrainedModel
from ..native.llama.modeling_llama import eager_attention_forward


class CTRLConfig(PreTrainedConfig):
    model_type = "ctrl"
    attribute_map = {"hidden_size": "n_embd", "num_hidden_layers": "n_layer",
                     "num_attention_heads": "n_head", "max_position_embeddings": "n_positions"}
    vocab_size: int = 246534
    n_positions: int = 256
    n_embd: int = 1280
    dff: int = 8192
    n_layer: int = 48
    n_head: int = 16
    resid_pdrop: float = 0.1
    embd_pdrop: float = 0.1
    layer_norm_epsilon: float = 1e-6
    initializer_range: float = 0.02
    tie_word_embeddings: bool = True
    use_cache: bool = True


class CTRLAttention(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.config = config
        self.head_dim = config.n_embd // config.n_head
        self.num_key_value_groups = 1
        self.is_causal = True
        self.index = index
        self.Wq = nn.Linear(config.n_embd, config.n_embd)
        self.Wk = nn.Linear(config.n_embd, config.n_embd)
        self.Wv = nn.Linear(config.n_embd, config.n_embd)
        self.dense = nn.Linear(config.n_embd, config.n_embd)

    def forward(self, x, attention_mask=None, cache=None, **kwargs):
        shape = (*x.shape[:2], -1, self.head_dim)
        query, key, value = (proj(x).view(shape).transpose(1, 2) for proj in (self.Wq, self.Wk, self.Wv))
        if cache is not None:
            key, value = cache.update(key, value, self.index)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = attention(self, query, key, value, attention_mask, scaling=self.head_dim**-0.5, **kwargs)
        return self.dense(context.reshape_as(x)), weights


class CTRLDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        self.multi_head_attention = CTRLAttention(config, index)
        self.ffn = nn.Sequential(nn.Linear(config.n_embd, config.dff), nn.ReLU(), nn.Linear(config.dff, config.n_embd))
        self.layernorm1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.layernorm2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.dropout = nn.Dropout(config.resid_pdrop)

    def forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        delta, _ = self.multi_head_attention(self.layernorm1(hidden_states), attention_mask, cache, **kwargs)
        x = hidden_states + self.dropout(delta)
        return x + self.dropout(self.ffn(self.layernorm2(x)))


class CTRLModel(AbsoluteDecoder, GPT2PreTrainedModel):
    config_class = CTRLConfig
    _no_split_modules = ["CTRLDecoderLayer"]
    _can_record_outputs = {"hidden_states": CTRLDecoderLayer, "attentions": CTRLAttention}

    def __init__(self, config):
        super().__init__(config)
        self.w = nn.Embedding(config.vocab_size, config.n_embd)
        self.embed_scale = config.n_embd**0.5
        self.h = nn.ModuleList(CTRLDecoderLayer(config, i) for i in range(config.n_layer))
        self.layernorm = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.dropout = nn.Dropout(config.embd_pdrop)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.w

    def position_embedding(self, ids):
        width = self.config.n_embd
        exponent = torch.arange(0, width, 2, device=ids.device).float() / width
        angles = ids[..., None] * 10000.0**(-exponent)
        return torch.cat((angles.sin(), angles[..., :width // 2].cos()), dim=-1)


class CTRLLMHeadModel(GPT2PreTrainedModel, GenerationMixin):
    config_class = CTRLConfig
    _no_split_modules = CTRLModel._no_split_modules
    _can_record_outputs = CTRLModel._can_record_outputs
    _tied_weights_keys = {"lm_head.weight": "transformer.w.weight"}
    forward = GPT2LMHeadModel.forward

    def __init__(self, config):
        super().__init__(config)
        self.transformer = CTRLModel(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)
        self.post_init()
