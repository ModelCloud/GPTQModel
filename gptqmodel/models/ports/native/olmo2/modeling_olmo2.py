# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OLMo 2 decoder with post-normalized residual branches."""

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.attention import eager_grouped_attn as eager_attn_forward
from gptqmodel_torch.attention import repeat_kv
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.llama_layers import LlamaRMSNorm
from gptqmodel_torch.nn import apply_rotary_pos_emb_cast as apply_rotary_pos_emb
from gptqmodel_torch.nn import rms_norm_with_float32_gain
from gptqmodel_torch.nn import rotate_half as rotate_half
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...residual_paths import lpcd_gqa
from ...rope_parameters import dynamic_rope_update
from ...runtime import (
    GenerationMixin,
    GenericForSequenceClassification,
    GradientCheckpointingLayer,
)
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from ..causal_lm_forward import SlicedCausalLMForward
from ..decoder_forward import CausalMaskDecoderForward528, PostNormDecoderForward
from ..decoder_rotary import DecoderRotaryEmbedding
from ..dense_attention import DenseGqaAttn
from ..dense_mlp import DenseDecoderMLP
from .configuration_olmo2 import Olmo2Config


class Olmo2RotaryEmbedding(DecoderRotaryEmbedding):
    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        angles = position_ids.float().unsqueeze(-1) * self.inv_freq.float()
        phase = torch.cat((angles, angles), dim=-1)
        return phase.cos() * self.attention_scaling, phase.sin() * self.attention_scaling


class Olmo2RMSNorm(LlamaRMSNorm):
    def forward(self, hidden_states):
        return rms_norm_with_float32_gain(hidden_states, self.weight, self.variance_epsilon)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Olmo2Attn(DenseGqaAttn):
    norm_class = Olmo2RMSNorm

    def __init__(self, config, layer_idx=None):
        super().__init__(config, layer_idx)
        self.q_norm = self.norm_class(config.attn_heads * self.head_dim, config.rms_norm_eps)
        self.k_norm = self.norm_class(config.kv_heads * self.head_dim, config.rms_norm_eps)

    @lpcd_gqa(norm_layout="flat")
    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        batch, length, _ = hidden_states.shape
        shape = (batch, length, -1, self.head_dim)
        q = self.q_norm(self.q(hidden_states)).reshape(shape).transpose(1, 2)
        k = self.k_norm(self.k(hidden_states)).reshape(shape).transpose(1, 2)
        v = self.v(hidden_states).reshape(shape).transpose(1, 2)
        if position_embeddings is not None:
            q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attn = self.config.attention_plan.kernel or eager_attn_forward
        context, weights = attn(self, q, k, v, attention_mask, scaling=self.scaling, dropout=self.attention_dropout if self.training else 0.0, **kwargs)
        return self.out(context.reshape(batch, length, -1)), weights


class Olmo2MLP(DenseDecoderMLP):
    pass


class Olmo2DecoderLayer(PostNormDecoderForward, GradientCheckpointingLayer):
    attn_class = Olmo2Attn
    norm_class = Olmo2RMSNorm
    mlp_class = Olmo2MLP

    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = self.attn_class(config, layer_idx)
        self.mlp = self.mlp_class(config)
        self.post_attn_layernorm = self.norm_class(self.hidden_size, config.rms_norm_eps)
        self.post_feedforward_layernorm = self.norm_class(self.hidden_size, config.rms_norm_eps)


class Olmo2ModelBase(NativeModelBase):
    config_class = Olmo2Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["Olmo2DecoderLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    _can_record_outputs = {"hidden_states": Olmo2DecoderLayer, "attentions": Olmo2Attn}


class Olmo2Model(CausalMaskDecoderForward528, Olmo2ModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(self.vocab, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(Olmo2DecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = Olmo2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Olmo2RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class Olmo2ForCausalLM(SlicedCausalLMForward, Olmo2ModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def __init__(self, config):
        super().__init__(config)
        self.model = Olmo2Model(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()


class Olmo2ForSequenceClassification(GenericForSequenceClassification, Olmo2ModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        Olmo2ModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = Olmo2Model(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


__all__ = ["Olmo2ForCausalLM", "Olmo2ForSequenceClassification", "Olmo2Model", "Olmo2ModelBase"]
