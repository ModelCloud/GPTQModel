# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch decoder and prediction heads for HunYuanDenseV1 checkpoints."""

from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.hunyuan_layers import hunyuan_position_qk
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    GenerationMixin,
    GenericForSequenceClassification,
    GradientCheckpointingLayer,
)
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from ..causal_lm_forward import IndexedCausalLMForward
from ..decoder_forward import DenseDecoderForward, PreNormDecoderForward
from ..dense_attention import DenseGqaAttn
from ..dense_mlp import DenseDecoderMLP
from ..llama.modeling_llama import LlamaRMSNorm as HunYuanDenseV1RMSNorm
from ..llama.modeling_llama import LlamaRotaryEmbedding as HunYuanDenseV1RotaryEmbedding
from ..llama.modeling_llama import eager_attn_forward
from .configuration_hunyuan_v1_dense import HunYuanDenseV1Config


class HunYuanDenseV1MLP(DenseDecoderMLP):
    pass


class HunYuanDenseV1Attn(DenseGqaAttn):
    norm_class = HunYuanDenseV1RMSNorm

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.query_layernorm = self.norm_class(self.head_dim, config.rms_norm_eps)
        self.key_layernorm = self.norm_class(self.head_dim, config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]

        def project(linear):
            projected = linear(hidden_states)
            return projected.reshape(batch, length, -1, self.head_dim).transpose(1, 2)

        rotations = tuple(table.unsqueeze(1) for table in position_embeddings)
        query, key = hunyuan_position_qk(
            project(self.q), project(self.k), rotations, self.query_layernorm, self.key_layernorm,
        )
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


class HunYuanDenseV1DecoderLayer(PreNormDecoderForward, GradientCheckpointingLayer):
    attn_class = HunYuanDenseV1Attn
    mlp_class = HunYuanDenseV1MLP
    norm_class = HunYuanDenseV1RMSNorm

    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = self.attn_class(config, layer_idx)
        self.mlp = self.mlp_class(config)
        self.input_layernorm = self.norm_class(self.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = self.norm_class(self.hidden_size, config.rms_norm_eps)


class HunYuanDenseV1ModelBase(NativeModelBase):
    config_class = HunYuanDenseV1Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["HunYuanDenseV1DecoderLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    _can_record_outputs = {"hidden_states": HunYuanDenseV1DecoderLayer, "attentions": HunYuanDenseV1Attn}


class HunYuanDenseV1Model(DenseDecoderForward, HunYuanDenseV1ModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(self.vocab, config.hidden_size, padding_idx=self.padding_idx)
        self.layers = nn.ModuleList(HunYuanDenseV1DecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = HunYuanDenseV1RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = HunYuanDenseV1RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class HunYuanDenseV1ForCausalLM(IndexedCausalLMForward, HunYuanDenseV1ModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def __init__(self, config):
        super().__init__(config)
        self.model = HunYuanDenseV1Model(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, self.vocab, bias=False)
        self.post_init()


class HunYuanDenseV1ForSequenceClassification(GenericForSequenceClassification, HunYuanDenseV1ModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        HunYuanDenseV1ModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = HunYuanDenseV1Model(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


__all__ = [
    "HunYuanDenseV1Model",
    "HunYuanDenseV1ForCausalLM",
    "HunYuanDenseV1ForSequenceClassification",
    "HunYuanDenseV1ModelBase",
]
