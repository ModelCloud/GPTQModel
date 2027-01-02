# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch decoder and prediction heads for StableLm checkpoints."""

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...residual_paths import lpcd_gqa, lpcd_residual_paths, parallel_residual_paths, sequential_residual_paths
from ...runtime import (
    GenerationMixin,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from ..causal_lm_forward import IndexedCausalLMForward
from ..decoder_forward import DenseDecoderForward
from ..dense_mlp import DenseDecoderMLP
from ..llama.modeling_llama import apply_rotary_pos_emb, eager_attn_forward
from ..phi.modeling_phi import PhiRotaryEmbedding as StableLmRotaryEmbedding
from .configuration_stablelm import StableLmConfig


class StableLmMLP(DenseDecoderMLP):
    pass


class StableLmLayerNormPerHead(nn.Module):
    initialize_unit_gain = True

    def __init__(self, width, heads, epsilon):
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(width, eps=epsilon, bias=False) for _ in range(heads))

    def forward(self, x):
        return torch.stack([norm(head) for norm, head in zip(self.norms, x.unbind(1))], dim=1)


class StableLmAttn(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.kv_groups = config.attn_heads // config.kv_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        query_width = self.head_dim * config.attn_heads
        kv_width = self.head_dim * config.kv_heads
        self.q = nn.Linear(config.hidden_size, query_width, bias=config.use_qkv_bias)
        self.k = nn.Linear(config.hidden_size, kv_width, bias=config.use_qkv_bias)
        self.v = nn.Linear(config.hidden_size, kv_width, bias=config.use_qkv_bias)
        self.out = nn.Linear(query_width, config.hidden_size, bias=False)
        self.qk_layernorm = config.qk_layernorm
        if self.qk_layernorm:
            self.q_norm = StableLmLayerNormPerHead(
                self.head_dim, config.attn_heads, config.layer_norm_eps
            )
            self.k_norm = StableLmLayerNormPerHead(
                self.head_dim, config.kv_heads, config.layer_norm_eps
            )

    @lpcd_gqa(norm_layout="heads_tokens")
    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]

        def project(linear):
            projected = linear(hidden_states)
            return projected.reshape(batch, length, -1, self.head_dim).transpose(1, 2)

        query, key = project(self.q), project(self.k)
        if self.qk_layernorm:
            query, key = self.q_norm(query), self.k_norm(key)
        width = position_embeddings[0].size(-1)
        rotated_q, rotated_k = apply_rotary_pos_emb(query[..., :width], key[..., :width], *position_embeddings)
        query = torch.cat((rotated_q, query[..., width:]), dim=-1)
        key = torch.cat((rotated_k, key[..., width:]), dim=-1)
        value = project(self.v)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        attn = self.config.attention_plan.kernel or eager_attn_forward
        context, weights = attn(
            self,
            query,
            key,
            value,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.out(context.reshape(batch, length, -1)), weights


class StableLmDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = StableLmAttn(config, layer_idx)
        self.mlp = StableLmMLP(config)
        self.input_layernorm = nn.LayerNorm(self.hidden_size, eps=config.layer_norm_eps)
        self.use_parallel_residual = config.use_parallel_residual
        if not self.use_parallel_residual:
            self.post_attn_layernorm = nn.LayerNorm(self.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout)

    @lpcd_residual_paths(lambda layer: (parallel_residual_paths(layer) if layer.use_parallel_residual else sequential_residual_paths(layer)))
    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        cache=None,
        use_cache=False,
        position_embeddings=None,
        **kwargs,
    ):
        normalized = self.input_layernorm(hidden_states)
        update, _ = self.self_attn(
            normalized,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
            **kwargs,
        )
        if self.use_parallel_residual:
            return hidden_states + update + self.dropout(self.mlp(normalized))
        residual = hidden_states + update
        return residual + self.dropout(self.mlp(self.post_attn_layernorm(residual)))


class StableLmModelBase(NativeModelBase):
    config_class = StableLmConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["StableLmDecoderLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    _can_record_outputs = {"hidden_states": StableLmDecoderLayer, "attentions": StableLmAttn}


class StableLmModel(DenseDecoderForward, StableLmModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(self.vocab, config.hidden_size, padding_idx=self.padding_idx)
        self.layers = nn.ModuleList(StableLmDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.rotary_emb = StableLmRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class StableLmForCausalLM(IndexedCausalLMForward, StableLmModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def __init__(self, config):
        super().__init__(config)
        self.model = StableLmModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, self.vocab, bias=False)
        self.post_init()


class StableLmForSequenceClassification(GenericForSequenceClassification, StableLmModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        StableLmModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = StableLmModel(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


class StableLmForTokenClassification(GenericForTokenClassification, StableLmModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        StableLmModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = StableLmModel(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(
            config.hidden_size, self.num_labels, bias=config.token_classification_bias
        )
        self.post_init()


__all__ = [
    "StableLmModel",
    "StableLmModelBase",
    "StableLmForCausalLM",
    "StableLmForSequenceClassification",
    "StableLmForTokenClassification",
]
