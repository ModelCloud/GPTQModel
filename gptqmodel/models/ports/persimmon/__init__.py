# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Persimmon decoder and classifiers with per-head Q/K normalization and partial RoPE."""
from torch import nn

from gptqmodel_torch.execution_traits import TOKEN_FORWARD, Objective
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.gpt_neox.modeling_gpt_neox import GPTNeoXMLP, GPTNeoXRotaryEmbedding, apply_rotary_pos_emb
from ..native.llama.configuration_llama import LlamaConfig
from ..native.llama.modeling_llama import LlamaForCausalLM, LlamaModel, LlamaModelBase, eager_attn_forward
from ..runtime import (
    GenerationMixin,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from ..runtime.parallel_plan import ParallelPlan


class PersimmonConfig(LlamaConfig):
    model_type = "persimmon"
    vocab_size: int = 262144
    hidden_size: int = 4096
    intermediate_size: int = 16384
    num_hidden_layers: int = 36
    num_attention_heads: int = 64
    hidden_act: str = "relu2"
    max_position_embeddings: int = 16384
    qk_layernorm: bool = True
    hidden_dropout: float = 0.0
    layer_norm_eps: float = 1e-5
    base_model_tp_plan = {}
    base_model_pp_plan = {}

    def __post_init__(self, **kwargs):
        kwargs.setdefault("partial_rotary_factor", 0.5)
        super().__post_init__(**kwargs)


class PersimmonAttn(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        self.config = config
        self.layer_idx = index
        self.head_dim = config.hidden_size // config.attn_heads
        self.kv_groups = 1
        self.is_causal = True
        self.fused_qkv = nn.Linear(config.hidden_size, 3 * config.hidden_size)
        self.out = nn.Linear(config.hidden_size, config.hidden_size)
        if config.qk_layernorm:
            self.q_norm = nn.LayerNorm(self.head_dim, eps=config.layer_norm_eps)
            self.k_norm = nn.LayerNorm(self.head_dim, eps=config.layer_norm_eps)

    def forward(self, hidden_states, attention_mask, position_embeddings, cache=None, **kwargs):
        batch, length, _ = hidden_states.shape
        fused = self.fused_qkv(hidden_states).reshape(batch, length, -1, 3, self.head_dim)
        query, key, value = fused.transpose(1, 2).unbind(3)
        if self.config.qk_layernorm:
            query, key = self.q_norm(query), self.k_norm(key)
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        attn = self.config.attention_plan.kernel or eager_attn_forward
        context, weights = attn(self, query, key, value, attention_mask,
                                     scaling=self.head_dim**-0.5,
                                     dropout=self.config.attention_dropout if self.training else 0.0, **kwargs)
        return self.out(context.reshape(batch, length, -1)), weights


class PersimmonDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, index):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_attn_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = PersimmonAttn(config, index)
        self.mlp = GPTNeoXMLP(config)
        self.dropout = nn.Dropout(config.hidden_dropout)

    def forward(self, hidden_states, **kwargs):
        output, _ = self.self_attn(self.input_layernorm(hidden_states), **kwargs)
        hidden_states = hidden_states + output
        return hidden_states + self.dropout(self.mlp(self.post_attn_layernorm(hidden_states)))


class PersimmonModel(LlamaModelBase):
    config_class = PersimmonConfig
    no_split_modules = ["PersimmonDecoderLayer"]
    _can_record_outputs = {"hidden_states": PersimmonDecoderLayer, "attentions": PersimmonAttn}
    forward = LlamaModel.forward

    @property
    def norm(self):
        return self.final_layernorm

    def __init__(self, config):
        super().__init__(config)
        self.token_embedding = nn.Embedding(config.vocab, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(PersimmonDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.rotary_emb = GPTNeoXRotaryEmbedding(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()


class PersimmonForCausalLM(LlamaModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    forward = LlamaForCausalLM.forward
    _tied_weights_keys = LlamaForCausalLM._tied_weights_keys
    parallel_defaults = ParallelPlan.lm_head()
    config_class = PersimmonConfig
    no_split_modules = PersimmonModel.no_split_modules
    _can_record_outputs = PersimmonModel._can_record_outputs

    def __init__(self, config):
        super().__init__(config)
        self.model = PersimmonModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.vocab = config.vocab
        self.post_init()


class PersimmonForSequenceClassification(GenericForSequenceClassification, LlamaModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    config_class = PersimmonConfig
    base_model_class = PersimmonModel
    no_split_modules = PersimmonModel.no_split_modules
    _can_record_outputs = PersimmonModel._can_record_outputs


class PersimmonForTokenClassification(GenericForTokenClassification, LlamaModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    config_class = PersimmonConfig
    base_model_class = PersimmonModel
    no_split_modules = PersimmonModel.no_split_modules
    _can_record_outputs = PersimmonModel._can_record_outputs
