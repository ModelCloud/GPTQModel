# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""StarCoder2 decoder and task heads implemented for GPTQModel."""

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import eager_grouped_attn as eager_attn_forward
from gptqmodel_torch.attention import repeat_kv
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.nn import apply_rotary_pos_emb as apply_rotary_pos_emb
from gptqmodel_torch.nn import rotate_half as rotate_half
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...rotary import RotaryEmbedding
from ...runtime import (
    BaseModelOutputWithPast,
    DynamicCache,
    GenerationMixin,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
    capture_outputs,
    create_causal_mask,
    create_sliding_window_causal_mask,
    merge_with_config_defaults,
)
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from ..causal_lm_forward import SlicedCausalLMForward
from .configuration_starcoder2 import Starcoder2Config


class Starcoder2RotaryEmbedding(RotaryEmbedding):
    pass


class Starcoder2Attn(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        width = config.hidden_size
        self.head_dim = config.head_dim
        self.kv_groups = config.attn_heads // config.kv_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.residual_dropout = config.residual_dropout
        self.is_causal = True
        q_width = self.head_dim * config.attn_heads
        kv_width = self.head_dim * config.kv_heads
        self.q = nn.Linear(width, q_width, bias=config.use_bias)
        self.k = nn.Linear(width, kv_width, bias=config.use_bias)
        self.v = nn.Linear(width, kv_width, bias=config.use_bias)
        self.out = nn.Linear(q_width, width, bias=config.use_bias)

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]

        def project(layer):
            return layer(hidden_states).reshape(batch, length, -1, self.head_dim).transpose(1, 2)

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
            sliding_window=self.config.sliding_window,
            **kwargs,
        )
        output = self.out(context.reshape(batch, length, -1))
        return F.dropout(output, self.residual_dropout, self.training), weights


class Starcoder2MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up = nn.Linear(config.hidden_size, config.intermediate_size, config.use_bias)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, config.use_bias)
        self.act = ACT2FN[config.hidden_act]
        self.residual_dropout = config.residual_dropout

    def forward(self, hidden_states):
        output = self.down(self.act(self.up(hidden_states)))
        return F.dropout(output, self.residual_dropout, self.training)


class Starcoder2DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Starcoder2Attn(config, layer_idx)
        self.mlp = Starcoder2MLP(config)
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.norm_epsilon)
        self.post_attn_layernorm = nn.LayerNorm(config.hidden_size, eps=config.norm_epsilon)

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
        attended, _ = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings, attention_mask, cache=cache, **kwargs
        )
        hidden_states = hidden_states + attended
        return hidden_states + self.mlp(self.post_attn_layernorm(hidden_states))


class Starcoder2ModelBase(NativeModelBase):
    config_class = Starcoder2Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["Starcoder2DecoderLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    _can_record_outputs = {"hidden_states": Starcoder2DecoderLayer, "attentions": Starcoder2Attn}


class Starcoder2Model(Starcoder2ModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.vocab = config.vocab
        self.padding_idx = config.pad_token_id
        self.token_embedding = nn.Embedding(self.vocab, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(Starcoder2DecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.norm_epsilon)
        self.rotary_emb = Starcoder2RotaryEmbedding(config)
        self.embedding_dropout = config.embedding_dropout
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds.")
        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + offset).unsqueeze(0)
        build_mask = create_causal_mask if self.config.sliding_window is None else create_sliding_window_causal_mask
        mask = build_mask(self.config, inputs_embeds, attention_mask, cache, position_ids)
        hidden = F.dropout(inputs_embeds, self.embedding_dropout, self.training)
        rotations = self.rotary_emb(hidden, position_ids)
        for layer in self.layers:
            hidden = layer(
                hidden,
                attention_mask=mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=rotations,
                **kwargs,
            )
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden), cache=cache)


class Starcoder2ForCausalLM(SlicedCausalLMForward, Starcoder2ModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def __init__(self, config):
        super().__init__(config)
        self.model = Starcoder2Model(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()


class Starcoder2ForSequenceClassification(GenericForSequenceClassification, Starcoder2ModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        Starcoder2ModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = Starcoder2Model(config)
        self.score = nn.Linear(config.hidden_size, config.labels, bias=False)
        self.post_init()


class Starcoder2ForTokenClassification(GenericForTokenClassification, Starcoder2ModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        Starcoder2ModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = Starcoder2Model(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(config.hidden_size, config.labels)
        self.post_init()


__all__ = [
    "Starcoder2ForCausalLM",
    "Starcoder2Model",
    "Starcoder2ModelBase",
    "Starcoder2ForSequenceClassification",
    "Starcoder2ForTokenClassification",
]
