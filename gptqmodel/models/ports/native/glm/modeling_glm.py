# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch decoder and prediction heads for Glm checkpoints."""

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    GenerationMixin,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from ..causal_lm_forward import IndexedCausalLMForward
from ..decoder_forward import DenseDecoderForward, PreNormDecoderForward
from ..helium.modeling_helium import apply_rotary_pos_emb
from ..llama.modeling_llama import LlamaRMSNorm, eager_attn_forward
from ..phi.modeling_phi import PhiRotaryEmbedding
from .configuration_glm import GlmConfig


class GlmRMSNorm(LlamaRMSNorm):
    pass


class GlmRotaryEmbedding(PhiRotaryEmbedding):
    pass


class GlmMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_up_proj = nn.Linear(config.hidden_size, config.intermediate_size * 2, bias=False)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.activation_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        gate, up = self.gate_up_proj(hidden_states).chunk(2, dim=-1)
        return self.down(self.activation_fn(gate) * up)


class GlmAttn(nn.Module):
    eager_attn = staticmethod(eager_attn_forward)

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
        self.q = nn.Linear(config.hidden_size, query_width, bias=config.attention_bias)
        self.k = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.v = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.out = nn.Linear(query_width, config.hidden_size, bias=False)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]

        def project(linear):
            projected = linear(hidden_states)
            return projected.reshape(batch, length, -1, self.head_dim).transpose(1, 2)

        query, key = project(self.q), project(self.k)
        width = position_embeddings[0].size(-1)
        rotated_q, rotated_k = apply_rotary_pos_emb(query[..., :width], key[..., :width], *position_embeddings)
        query = torch.cat((rotated_q, query[..., width:]), dim=-1)
        key = torch.cat((rotated_k, key[..., width:]), dim=-1)
        value = project(self.v)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        attn = self.config.attention_plan.kernel or self.eager_attn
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


class GlmDecoderLayer(PreNormDecoderForward, GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = GlmAttn(config, layer_idx)
        self.mlp = GlmMLP(config)
        self.input_layernorm = GlmRMSNorm(self.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = GlmRMSNorm(self.hidden_size, config.rms_norm_eps)


class GlmModelBase(NativeModelBase):
    config_class = GlmConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["GlmDecoderLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    _can_record_outputs = {"hidden_states": GlmDecoderLayer, "attentions": GlmAttn}


class GlmModel(DenseDecoderForward, GlmModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(self.vocab, config.hidden_size, padding_idx=self.padding_idx)
        self.layers = nn.ModuleList(GlmDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = GlmRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = GlmRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class GlmForCausalLM(IndexedCausalLMForward, GlmModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def __init__(self, config):
        super().__init__(config)
        self.model = GlmModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, self.vocab, bias=False)
        self.post_init()


class GlmForSequenceClassification(GenericForSequenceClassification, GlmModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        GlmModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = GlmModel(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


class GlmForTokenClassification(GenericForTokenClassification, GlmModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        GlmModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = GlmModel(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(
            config.hidden_size, self.num_labels, bias=config.token_classification_bias
        )
        self.post_init()


__all__ = [
    "GlmModel",
    "GlmModelBase",
    "GlmForCausalLM",
    "GlmForSequenceClassification",
    "GlmForTokenClassification",
]
