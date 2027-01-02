# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPTJ decoder and task heads implemented for GPTQModel."""

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.gptj_ops import apply_rotary_pos_emb as apply_rotary_pos_emb
from gptqmodel_torch.gptj_ops import create_sinusoidal_positions as create_sinusoidal_positions
from gptqmodel_torch.gptj_ops import eager_attn_forward
from gptqmodel_torch.gptj_ops import rotate_every_two as rotate_every_two
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    DynamicCache,
    GenerationMixin,
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GradientCheckpointingLayer,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    merge_with_config_defaults,
    slice_logits_to_keep,
)
from ...runtime import initialization as init
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from .configuration_gptj import GPTJConfig


class GPTJRotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.max_positions = config.n_positions
        self.pos_embd_dim = config.rotary_dim or config.n_embd
        self.register_buffer(
            "embed_positions", create_sinusoidal_positions(self.max_positions, self.pos_embd_dim), persistent=False
        )

    def forward(self, x, position_ids):
        return self.embed_positions[position_ids].chunk(2, dim=-1)


class GPTJAttn(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.is_causal = True
        self.embed_dim = config.n_embd
        self.attn_heads = config.attn_heads
        self.head_dim = self.embed_dim // config.attn_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attn_pdrop
        self.rotary_dim = config.rotary_dim
        self.k = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.v = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.q = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.out = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.resid_dropout = nn.Dropout(config.resid_pdrop)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        batch, length, width = hidden_states.shape
        shape = (batch, length, self.attn_heads, self.head_dim)
        query = self.q(hidden_states).view(shape)
        key = self.k(hidden_states).view(shape)
        value = self.v(hidden_states).view(shape)

        def rotate(states):
            n = self.rotary_dim or self.head_dim
            prefix = apply_rotary_pos_emb(states[..., :n], *position_embeddings)
            return torch.cat((prefix, states[..., n:]), dim=-1).transpose(1, 2)

        query, key = rotate(query), rotate(key)
        value = value.transpose(1, 2)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        backend = self.config.attention_plan.kernel or eager_attn_forward
        context, weights = backend(
            self,
            query.to(value.dtype),
            key.to(value.dtype),
            value,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.resid_dropout(self.out(context.reshape(batch, length, width))), weights


class GPTJMLP(nn.Module):
    def __init__(self, intermediate_size, config):
        super().__init__()
        self.up = nn.Linear(config.n_embd, intermediate_size)
        self.down = nn.Linear(intermediate_size, config.n_embd)
        self.act = ACT2FN[config.activation_function]
        self.dropout = nn.Dropout(config.resid_pdrop)

    def forward(self, hidden_states):
        return self.dropout(self.down(self.act(self.up(hidden_states))))


class GPTJBlock(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.self_attn = GPTJAttn(config, layer_idx)
        self.mlp = GPTJMLP(config.n_inner or 4 * config.n_embd, config)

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
        attended, _ = self.self_attn(normalized, position_embeddings, attention_mask, cache=cache, **kwargs)
        return attended + self.mlp(normalized) + hidden_states


class GPTJModelBase(NativeModelBase):
    config_class = GPTJConfig
    base_model_prefix = "transformer"
    supports_gradient_checkpointing = True
    _keys_to_ignore_on_load_unexpected = {"attn.bias", "attn.masked_bias"}

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, GPTJRotaryEmbedding):
            init.copy_(module.embed_positions, create_sinusoidal_positions(module.max_positions, module.pos_embd_dim))

    no_split_modules = ["GPTJBlock"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    _can_record_outputs = {"hidden_states": GPTJBlock, "attentions": GPTJAttn}


class GPTJModel(GPTJModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.vocab = config.vocab
        self.embed_dim = config.n_embd
        self.token_embedding = nn.Embedding(self.vocab, self.embed_dim)
        self.drop = nn.Dropout(config.embd_pdrop)
        self.h = nn.ModuleList(GPTJBlock(config, i) for i in range(config.layers_hidden))
        self.final_layernorm = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_epsilon)
        self.rotary_emb = GPTJRotaryEmbedding(config)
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
        cache=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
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
        if token_type_ids is not None:
            inputs_embeds = inputs_embeds + self.token_embedding(token_type_ids)
        hidden = self.drop(inputs_embeds)
        rotations = self.rotary_emb(hidden, position_ids)
        for layer in self.h:
            hidden = layer(
                hidden,
                attention_mask=mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=rotations,
                **kwargs,
            )
        return BaseModelOutputWithPast(last_hidden_state=self.final_layernorm(hidden), cache=cache)


class GPTJForCausalLM(GPTJModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "transformer.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head(fsdp=False)

    def __init__(self, config):
        super().__init__(config)
        self.transformer = GPTJModel(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=True)
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        cache=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        result = self.transformer(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(result.last_hidden_state, logits_to_keep)).float()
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


class GPTJForSequenceClassification(GenericForSequenceClassification, GPTJModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    base_model_prefix = "transformer"

    def __init__(self, config):
        GPTJModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.transformer = GPTJModel(config)
        self.score = nn.Linear(config.hidden_size, config.labels, bias=False)
        self.post_init()


class GPTJForQuestionAnswering(GenericForQuestionAnswering, GPTJModelBase):
    objective = Objective.QUESTION_ANSWERING
    base_model_prefix = "transformer"

    def __init__(self, config):
        GPTJModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.transformer = GPTJModel(config)
        self.qa_outputs = nn.Linear(config.n_embd, 2)
        self.post_init()

    def get_input_embeddings(self):
        return self.transformer.token_embedding

    def set_input_embeddings(self, value):
        self.transformer.token_embedding = value


__all__ = [
    "GPTJForCausalLM",
    "GPTJModel",
    "GPTJModelBase",
    "GPTJForQuestionAnswering",
    "GPTJForSequenceClassification",
]
