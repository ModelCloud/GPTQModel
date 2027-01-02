# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch decoder and prediction heads for Exaone4."""

from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.attention import eager_grouped_attn as eager_attn_forward
from gptqmodel_torch.attention import repeat_kv
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.llama_layers import LlamaRMSNorm
from gptqmodel_torch.nn import apply_rotary_pos_emb as apply_rotary_pos_emb
from gptqmodel_torch.nn import rotate_half as rotate_half
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...rotary import RotaryEmbedding
from ...runtime import (
    GenerationMixin,
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from ..causal_lm_forward import SlicedCausalLMForward
from ..decoder_forward import LayerTypeMaskDecoderForward
from ..dense_mlp import DenseDecoderMLP
from .configuration_exaone4 import Exaone4Config


class Exaone4RMSNorm(LlamaRMSNorm):
    pass


class Exaone4RotaryEmbedding(RotaryEmbedding):
    pass


class Exaone4Attn(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim
        self.scaling = self.head_dim ** -0.5
        self.kv_groups = config.attn_heads // config.kv_heads
        self.attn_heads = config.attn_heads
        self.kv_heads = config.kv_heads
        self.hidden_size = config.hidden_size
        self.sliding_window = config.sliding_window
        self.sliding_window_pattern = config.sliding_window_pattern
        self.is_sliding = config.layer_types[layer_idx] == "sliding_attention"
        self.is_causal = True
        self.attention_dropout = config.attention_dropout
        query_width = self.head_dim * config.attn_heads
        kv_width = self.head_dim * config.kv_heads
        self.q = nn.Linear(config.hidden_size, query_width, bias=False)
        self.k = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.v = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.out = nn.Linear(query_width, config.hidden_size, bias=False)
        self.q_norm = Exaone4RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Exaone4RMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        def project(linear):
            return linear(hidden_states).reshape(batch, length, -1, self.head_dim).transpose(1, 2)

        query = self.q_norm(project(self.q))
        key = self.k_norm(project(self.k))
        if self.is_sliding:
            query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        value = project(self.v)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        attend = self.config.attention_plan.kernel or eager_attn_forward
        context, weights = attend(self, query, key, value, attention_mask, scaling=self.scaling,
                                  sliding_window=self.sliding_window if self.is_sliding else None,
                                  dropout=self.attention_dropout if self.training else 0.0, **kwargs)
        return self.out(context.reshape(batch, length, -1)), weights


class Exaone4MLP(DenseDecoderMLP):
    pass


class Exaone4DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Exaone4Attn(config, layer_idx)
        self.mlp = Exaone4MLP(config)
        self.post_attn_layernorm = Exaone4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_feedforward_layernorm = Exaone4RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None, use_cache=False,
                position_embeddings=None, **kwargs):
        attended, _ = self.self_attn(hidden_states, position_embeddings=position_embeddings,
                                     attention_mask=attention_mask, cache=cache, position_ids=position_ids, **kwargs)
        residual = hidden_states + self.post_attn_layernorm(attended)
        return residual + self.post_feedforward_layernorm(self.mlp(residual))


class Exaone4ModelBase(NativeModelBase):
    config_class = Exaone4Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["Exaone4DecoderLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    _can_record_outputs = {"hidden_states": Exaone4DecoderLayer, "attentions": Exaone4Attn}


class Exaone4Model(Exaone4ModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(self.vocab, config.hidden_size, padding_idx=self.padding_idx)
        self.layers = nn.ModuleList(Exaone4DecoderLayer(config, index) for index in range(config.layers_hidden))
        self.norm = Exaone4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Exaone4RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    forward = LayerTypeMaskDecoderForward.forward


class Exaone4ForCausalLM(SlicedCausalLMForward, Exaone4ModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def __init__(self, config):
        super().__init__(config)
        self.model = Exaone4Model(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, self.vocab, bias=False)
        self.post_init()


class Exaone4ForSequenceClassification(GenericForSequenceClassification, Exaone4ModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        Exaone4ModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = Exaone4Model(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


class Exaone4ForTokenClassification(GenericForTokenClassification, Exaone4ModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        Exaone4ModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = Exaone4Model(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=config.token_classification_bias)
        self.post_init()


class Exaone4ForQuestionAnswering(GenericForQuestionAnswering, Exaone4ModelBase):
    objective = Objective.QUESTION_ANSWERING
    base_model_prefix = "transformer"

    def __init__(self, config):
        Exaone4ModelBase.__init__(self, config)
        self.transformer = Exaone4Model(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()


__all__ = ["Exaone4ModelBase", "Exaone4Model", "Exaone4ForCausalLM", "Exaone4ForSequenceClassification",
           "Exaone4ForTokenClassification", "Exaone4ForQuestionAnswering"]
