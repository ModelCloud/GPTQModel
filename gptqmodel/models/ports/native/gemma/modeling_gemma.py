# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch decoder and prediction heads for Gemma."""

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.attention import eager_grouped_attn as eager_attn_forward
from gptqmodel_torch.attention import repeat_kv
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.nn import apply_rotary_pos_emb as apply_rotary_pos_emb
from gptqmodel_torch.nn import rotate_half as rotate_half
from gptqmodel_torch.qwen_delta import OffsetRMSNorm
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...residual_paths import lpcd_gqa, lpcd_residual_paths, sequential_residual_paths
from ...rotary import RotaryEmbedding
from ...runtime import (
    GenerationMixin,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from ...runtime import initialization as init
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from ..causal_lm_forward import SlicedCausalLMForward
from ..decoder_forward import CausalMaskDecoderForward
from ..dense_attention import DenseGqaAttn
from ..dense_mlp import DenseDecoderMLP
from .configuration_gemma import GemmaConfig


class GemmaTextScaledWordEmbedding(nn.Embedding):
    def __init__(self, num_embeddings, embedding_dim, padding_idx, embed_scale=1.0):
        super().__init__(num_embeddings, embedding_dim, padding_idx=padding_idx)
        self.scalar_embed_scale = embed_scale
        self.register_buffer("embed_scale", torch.tensor(embed_scale), persistent=False)

    def forward(self, input_ids):
        return super().forward(input_ids) * self.embed_scale.to(self.weight.dtype)


class GemmaRMSNorm(OffsetRMSNorm):
    pass


class GemmaRotaryEmbedding(RotaryEmbedding):
    pass


class GemmaAttn(DenseGqaAttn):
    rotate = staticmethod(apply_rotary_pos_emb)

    def __init__(self, config, layer_idx=None):
        super().__init__(config, layer_idx)
        self.is_causal = not config.use_bidirectional_attention

    @lpcd_gqa()
    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        def project(linear):
            return linear(hidden_states).reshape(batch, length, -1, self.head_dim).transpose(1, 2)

        query, key = self.rotate(project(self.q), project(self.k), *position_embeddings)
        value = project(self.v)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        attend = self.config.attention_plan.kernel or eager_attn_forward
        context, weights = attend(self, query, key, value, attention_mask, scaling=self.scaling,
                                  dropout=self.attention_dropout if self.training else 0.0, **kwargs)
        return self.out(context.reshape(batch, length, -1)), weights


class GemmaMLP(DenseDecoderMLP):
    pass


class GemmaDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = GemmaAttn(config, layer_idx)
        self.mlp = GemmaMLP(config)
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = GemmaRMSNorm(config.hidden_size, config.rms_norm_eps)

    @lpcd_residual_paths(sequential_residual_paths)
    def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None, use_cache=False,
                position_embeddings=None, **kwargs):
        attended, _ = self.self_attn(self.input_layernorm(hidden_states), position_embeddings=position_embeddings,
                                     attention_mask=attention_mask, cache=cache, position_ids=position_ids, **kwargs)
        residual = hidden_states + attended
        return residual + self.mlp(self.post_attn_layernorm(residual))


class GemmaModelBase(NativeModelBase):
    config_class = GemmaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["GemmaDecoderLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    _can_record_outputs = {"hidden_states": GemmaDecoderLayer, "attentions": GemmaAttn}


    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, GemmaRMSNorm):
            init.zeros_(module.weight)
        elif isinstance(module, GemmaTextScaledWordEmbedding):
            init.constant_(module.embed_scale, module.scalar_embed_scale)


class GemmaModel(CausalMaskDecoderForward, GemmaModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = GemmaTextScaledWordEmbedding(
            self.vocab, config.hidden_size, self.padding_idx, config.hidden_size ** 0.5
        )
        self.layers = nn.ModuleList(GemmaDecoderLayer(config, index) for index in range(config.layers_hidden))
        self.norm = GemmaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = GemmaRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class GemmaForCausalLM(SlicedCausalLMForward, GemmaModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def __init__(self, config):
        super().__init__(config)
        self.model = GemmaModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, self.vocab, bias=False)
        self.post_init()


class GemmaForSequenceClassification(GenericForSequenceClassification, GemmaModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        GemmaModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = GemmaModel(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


class GemmaForTokenClassification(GenericForTokenClassification, GemmaModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        GemmaModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = GemmaModel(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=config.token_classification_bias)
        self.post_init()


__all__ = ["GemmaModelBase", "GemmaModel", "GemmaForCausalLM", "GemmaForSequenceClassification",
           "GemmaForTokenClassification"]
