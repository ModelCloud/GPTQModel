# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Conditional Transformer Language Model with sinusoidal position encoding."""
import torch
from torch import nn

from gptqmodel_torch.execution_traits import TOKEN_FORWARD, Objective
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..absolute_decoder import AbsoluteDecoder
from ..configuration import ModelingConfig
from ..native.gpt2.modeling_gpt2 import GPT2LMHeadModel, GPT2ModelBase
from ..native.llama.modeling_llama import eager_attn_forward
from ..runtime import GenerationMixin, GenericForSequenceClassification, GradientCheckpointingLayer


class CTRLConfig(ModelingConfig):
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


class CTRLAttn(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.config = config
        self.head_dim = config.n_embd // config.attn_heads
        self.kv_groups = 1
        self.is_causal = True
        self.index = index
        self.q = nn.Linear(config.n_embd, config.n_embd)
        self.k = nn.Linear(config.n_embd, config.n_embd)
        self.v = nn.Linear(config.n_embd, config.n_embd)
        self.out = nn.Linear(config.n_embd, config.n_embd)

    def forward(self, x, attention_mask=None, cache=None, **kwargs):
        shape = (*x.shape[:2], -1, self.head_dim)
        query, key, value = (proj(x).view(shape).transpose(1, 2) for proj in (self.q, self.k, self.v))
        if cache is not None:
            key, value = cache.update(key, value, self.index)
        attn = self.config.attention_plan.kernel or eager_attn_forward
        context, weights = attn(self, query, key, value, attention_mask, scaling=self.head_dim**-0.5, **kwargs)
        return self.out(context.reshape_as(x)), weights


class CTRLDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        self.self_attn = CTRLAttn(config, index)
        self.mlp = nn.Sequential(nn.Linear(config.n_embd, config.dff), nn.ReLU(), nn.Linear(config.dff, config.n_embd))
        self.layernorm1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.layernorm2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.dropout = nn.Dropout(config.resid_pdrop)

    def forward(self, hidden_states, attention_mask=None, cache=None, **kwargs):
        delta, _ = self.self_attn(self.layernorm1(hidden_states), attention_mask, cache, **kwargs)
        x = hidden_states + self.dropout(delta)
        return x + self.dropout(self.mlp(self.layernorm2(x)))


class CTRLModel(AbsoluteDecoder, GPT2ModelBase):
    config_class = CTRLConfig
    no_split_modules = ["CTRLDecoderLayer"]
    _can_record_outputs = {"hidden_states": CTRLDecoderLayer, "attentions": CTRLAttn}

    def __init__(self, config):
        super().__init__(config)
        self.w = nn.Embedding(config.vocab, config.n_embd)
        self.embed_scale = config.n_embd**0.5
        self.h = nn.ModuleList(CTRLDecoderLayer(config, i) for i in range(config.layers_hidden))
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


class CTRLLMHeadModel(GPT2ModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    config_class = CTRLConfig
    no_split_modules = CTRLModel.no_split_modules
    _can_record_outputs = CTRLModel._can_record_outputs
    _tied_weights_keys = {"lm_head.weight": "transformer.w.weight"}
    forward = GPT2LMHeadModel.forward

    def __init__(self, config):
        super().__init__(config)
        self.transformer = CTRLModel(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab)
        self.post_init()


class CTRLForSequenceClassification(GenericForSequenceClassification, GPT2ModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = CTRLConfig
    base_model_class = CTRLModel
    base_model_prefix = "transformer"
    no_split_modules = CTRLModel.no_split_modules
    _can_record_outputs = CTRLModel._can_record_outputs

    def get_input_embeddings(self):
        return self.transformer.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.transformer.w = value
