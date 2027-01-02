# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch decoder and prediction heads for SeedOss checkpoints."""

from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    GenerationMixin,
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from ..causal_lm_forward import IndexedCausalLMForward
from ..decoder_forward import DenseDecoderForward
from ..llama.modeling_llama import LlamaMLP as SeedOssMLP
from ..llama.modeling_llama import LlamaRMSNorm as SeedOssRMSNorm
from ..llama.modeling_llama import LlamaRotaryEmbedding as SeedOssRotaryEmbedding
from ..llama.modeling_llama import apply_rotary_pos_emb, eager_attn_forward
from .configuration_seed_oss import SeedOssConfig


class SeedOssAttn(nn.Module):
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
        self.out = nn.Linear(query_width, config.hidden_size, bias=config.attention_out_bias)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]

        def project(linear):
            projected = linear(hidden_states)
            return projected.reshape(batch, length, -1, self.head_dim).transpose(1, 2)

        query, key = apply_rotary_pos_emb(project(self.q), project(self.k), *position_embeddings)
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


class SeedOssDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.residual_dropout = config.residual_dropout
        self.hidden_size = config.hidden_size
        self.self_attn = SeedOssAttn(config, layer_idx)
        self.mlp = SeedOssMLP(config)
        self.input_layernorm = SeedOssRMSNorm(self.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = SeedOssRMSNorm(self.hidden_size, config.rms_norm_eps)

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
        update, _ = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            position_ids=position_ids,
            **kwargs,
        )
        residual = hidden_states + F.dropout(update, self.residual_dropout, self.training)
        update = self.mlp(self.post_attn_layernorm(residual))
        return residual + F.dropout(update, self.residual_dropout, self.training)


class SeedOssModelBase(NativeModelBase):
    config_class = SeedOssConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["SeedOssDecoderLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    _can_record_outputs = {"hidden_states": SeedOssDecoderLayer, "attentions": SeedOssAttn}


class SeedOssModel(DenseDecoderForward, SeedOssModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(self.vocab, config.hidden_size, padding_idx=self.padding_idx)
        self.layers = nn.ModuleList(SeedOssDecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = SeedOssRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = SeedOssRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class SeedOssForCausalLM(IndexedCausalLMForward, SeedOssModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def __init__(self, config):
        super().__init__(config)
        self.model = SeedOssModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, self.vocab, bias=False)
        self.post_init()


class SeedOssForSequenceClassification(GenericForSequenceClassification, SeedOssModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        SeedOssModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = SeedOssModel(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


class SeedOssForQuestionAnswering(GenericForQuestionAnswering, SeedOssModelBase):
    objective = Objective.QUESTION_ANSWERING
    base_model_prefix = "transformer"

    def __init__(self, config):
        SeedOssModelBase.__init__(self, config)
        self.transformer = SeedOssModel(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()


class SeedOssForTokenClassification(GenericForTokenClassification, SeedOssModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        SeedOssModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = SeedOssModel(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(
            config.hidden_size, self.num_labels, bias=config.token_classification_bias
        )
        self.post_init()


__all__ = [
    "SeedOssModel",
    "SeedOssModelBase",
    "SeedOssForCausalLM",
    "SeedOssForSequenceClassification",
    "SeedOssForQuestionAnswering",
    "SeedOssForTokenClassification",
]
