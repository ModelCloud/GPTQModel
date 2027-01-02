# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch decoder and prediction heads for Apertus."""

from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.apertus_layers import ApertusMLP
from gptqmodel_torch.attention import eager_masked_grouped_attn as eager_attn_forward
from gptqmodel_torch.attention import split_heads
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.llama_layers import LlamaRMSNorm
from gptqmodel_torch.nn import apply_rotary_pos_emb as apply_rotary_pos_emb
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...rotary import RotaryEmbedding
from ...runtime import (
    GenerationMixin,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from ..causal_lm_forward import SlicedCausalLMForward
from ..decoder_forward import CausalMaskDecoderForward
from ..dense_attention import DenseGqaAttn
from .configuration_apertus import ApertusConfig


class ApertusRMSNorm(LlamaRMSNorm):
    pass


class ApertusRotaryEmbedding(RotaryEmbedding):
    pass


class ApertusAttn(DenseGqaAttn):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.q_norm = ApertusRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = ApertusRMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        def project(linear):
            return split_heads(linear(hidden_states), self.head_dim).transpose(1, 2)

        query = self.q_norm(project(self.q))
        key = self.k_norm(project(self.k))
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        value = project(self.v)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        attend = self.config.attention_plan.kernel or eager_attn_forward
        context, weights = attend(self, query, key, value, attention_mask, scaling=self.scaling,
                                  dropout=self.attention_dropout if self.training else 0.0, **kwargs)
        return self.out(context.reshape(batch, length, -1)), weights


class ApertusDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = ApertusAttn(config, layer_idx)
        self.mlp = ApertusMLP(config)
        self.input_layernorm = ApertusRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.feedforward_layernorm = ApertusRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None, use_cache=False,
                position_embeddings=None, **kwargs):
        attended, _ = self.self_attn(self.input_layernorm(hidden_states), position_embeddings=position_embeddings,
                                     attention_mask=attention_mask, cache=cache, position_ids=position_ids, **kwargs)
        residual = hidden_states + attended
        return residual + self.mlp(self.feedforward_layernorm(residual))


class ApertusModelBase(NativeModelBase):
    config_class = ApertusConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["ApertusDecoderLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    _can_record_outputs = {"hidden_states": ApertusDecoderLayer, "attentions": ApertusAttn}


class ApertusModel(CausalMaskDecoderForward, ApertusModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(self.vocab, config.hidden_size, padding_idx=self.padding_idx)
        self.layers = nn.ModuleList(ApertusDecoderLayer(config, index) for index in range(config.layers_hidden))
        self.norm = ApertusRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = ApertusRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class ApertusForCausalLM(SlicedCausalLMForward, ApertusModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def __init__(self, config):
        super().__init__(config)
        self.model = ApertusModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, self.vocab, bias=False)
        self.post_init()


class ApertusForTokenClassification(GenericForTokenClassification, ApertusModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        ApertusModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = ApertusModel(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=config.token_classification_bias)
        self.post_init()


__all__ = ["ApertusModel", "ApertusForCausalLM", "ApertusForTokenClassification", "ApertusModelBase"]
