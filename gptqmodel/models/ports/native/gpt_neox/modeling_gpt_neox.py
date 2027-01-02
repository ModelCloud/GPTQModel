# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPTNeoX decoder and task heads implemented for GPTQModel."""

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import eager_attn as eager_attn_forward
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.nn import apply_partial_rotary_pos_emb as apply_rotary_pos_emb
from gptqmodel_torch.nn import rotate_half as rotate_half
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...rotary import RotaryEmbedding
from ...runtime import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    DynamicCache,
    GenerationMixin,
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from .configuration_gpt_neox import GPTNeoXConfig


class GPTNeoXRotaryEmbedding(RotaryEmbedding):
    pass


class GPTNeoXAttn(nn.Module):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        width = config.hidden_size
        self.head_dim = width // config.attn_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.rotary_ndims = int(self.head_dim * config.rope_parameters.get("partial_rotary_factor", 1.0))
        self.fused_qkv = nn.Linear(width, 3 * width, bias=config.attention_bias)
        self.out = nn.Linear(width, width, bias=config.attention_bias)

    def forward(self, hidden_states, attention_mask, layer_past=None, position_embeddings=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        packed = self.fused_qkv(hidden_states).reshape(batch, length, -1, 3 * self.head_dim).transpose(1, 2)
        query, key, value = packed.chunk(3, dim=-1)
        query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        if layer_past is not None:
            key, value = layer_past.update(key, value, self.layer_idx)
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
        output = self.out(context.reshape(batch, length, -1))
        return output, weights


class GPTNeoXMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.up = nn.Linear(config.hidden_size, config.intermediate_size)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size)
        self.act = ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        return self.down(self.act(self.up(hidden_states)))


class GPTNeoXLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.use_parallel_residual = config.use_parallel_residual
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_attn_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_attn_dropout = nn.Dropout(config.hidden_dropout)
        self.post_mlp_dropout = nn.Dropout(config.hidden_dropout)
        self.self_attn = GPTNeoXAttn(config, layer_idx)
        self.mlp = GPTNeoXMLP(config)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, use_cache=False, layer_past=None,
                position_embeddings=None, **kwargs):
        attended, _ = self.self_attn(self.input_layernorm(hidden_states), attention_mask, layer_past,
                                      position_embeddings, **kwargs)
        attended = self.post_attn_dropout(attended)
        if self.use_parallel_residual:
            feed = self.post_mlp_dropout(self.mlp(self.post_attn_layernorm(hidden_states)))
            return feed + attended + hidden_states
        hidden_states = hidden_states + attended
        return self.post_mlp_dropout(self.mlp(self.post_attn_layernorm(hidden_states))) + hidden_states


class GPTNeoXModelBase(NativeModelBase):
    config_class = GPTNeoXConfig
    base_model_prefix = "gpt_neox"
    supports_gradient_checkpointing = True
    no_split_modules = ["GPTNeoXLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    _can_record_outputs = {"hidden_states": GPTNeoXLayer, "attentions": GPTNeoXAttn}


class GPTNeoXModel(GPTNeoXModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.vocab = config.vocab
        self.padding_idx = config.pad_token_id
        self.token_embedding = nn.Embedding(self.vocab, config.hidden_size)
        self.emb_dropout = nn.Dropout(config.hidden_dropout)
        self.layers = nn.ModuleList(GPTNeoXLayer(config, i) for i in range(config.layers_hidden))
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.rotary_emb = GPTNeoXRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = value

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
        mask = create_causal_mask(self.config, inputs_embeds, attention_mask, cache, position_ids)
        hidden = self.emb_dropout(inputs_embeds)
        rotations = self.rotary_emb(hidden, position_ids)
        for layer in self.layers:
            hidden = layer(
                hidden,
                attention_mask=mask,
                position_ids=position_ids,
                layer_past=cache,
                use_cache=use_cache,
                position_embeddings=rotations,
                **kwargs,
            )
        return BaseModelOutputWithPast(last_hidden_state=self.final_layernorm(hidden), cache=cache)


class GPTNeoXForCausalLM(GPTNeoXModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "gpt_neox.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def __init__(self, config):
        super().__init__(config)
        self.gpt_neox = GPTNeoXModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        result = self.gpt_neox(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(result.last_hidden_state, logits_to_keep))
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab, **kwargs)
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=result.cache,
            hidden_states=result.hidden_states,
            attentions=result.attentions,
        )


class GPTNeoXForSequenceClassification(GenericForSequenceClassification, GPTNeoXModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    base_model_prefix = "gpt_neox"

    def __init__(self, config):
        GPTNeoXModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.gpt_neox = GPTNeoXModel(config)
        self.score = nn.Linear(config.hidden_size, config.labels, bias=False)
        self.post_init()


class GPTNeoXForTokenClassification(GenericForTokenClassification, GPTNeoXModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    base_model_prefix = "gpt_neox"

    def __init__(self, config):
        GPTNeoXModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.gpt_neox = GPTNeoXModel(config)
        probability = config.classifier_dropout
        if probability is None:
            probability = config.hidden_dropout
        self.dropout = nn.Dropout(probability)
        self.classifier = nn.Linear(config.hidden_size, config.labels)
        self.post_init()


    @property
    def score(self):
        return self.classifier


class GPTNeoXForQuestionAnswering(GenericForQuestionAnswering, GPTNeoXModelBase):
    objective = Objective.QUESTION_ANSWERING
    base_model_prefix = "gpt_neox"

    def __init__(self, config):
        GPTNeoXModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.gpt_neox = GPTNeoXModel(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()

    def get_input_embeddings(self):
        return self.gpt_neox.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.gpt_neox.set_input_embeddings(value)


__all__ = [
    "GPTNeoXLayer",
    "GPTNeoXForQuestionAnswering",
    "GPTNeoXForCausalLM",
    "GPTNeoXModel",
    "GPTNeoXModelBase",
    "GPTNeoXForSequenceClassification",
    "GPTNeoXForTokenClassification",
]
