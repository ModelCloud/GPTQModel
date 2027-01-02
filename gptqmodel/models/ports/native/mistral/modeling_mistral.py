# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Mistral decoder with grouped-query attention and a rolling attention window."""

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.attention import eager_grouped_attn as eager_attn_forward
from gptqmodel_torch.attention import repeat_kv
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.llama_layers import LlamaRMSNorm
from gptqmodel_torch.nn import apply_rotary_pos_emb as apply_rotary_pos_emb
from gptqmodel_torch.nn import rotate_half as rotate_half
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...residual_paths import lpcd_gqa, lpcd_residual_paths, sequential_residual_paths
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
    create_sliding_window_causal_mask,
    merge_with_config_defaults,
)
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from ..dense_mlp import ActivatedGatedMLP
from .configuration_mistral import MistralConfig


class MistralRotaryEmbedding(RotaryEmbedding):
    pass


class MistralRMSNorm(LlamaRMSNorm):
    pass


class MistralMLP(ActivatedGatedMLP):
    def __init__(self, config):
        super().__init__(config.hidden_size, config.intermediate_size, config.hidden_act, bias=False)


class MistralAttn(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim or config.hidden_size // config.attn_heads
        self.kv_groups = config.attn_heads // config.kv_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        width = config.hidden_size
        q_width = self.head_dim * config.attn_heads
        kv_width = self.head_dim * config.kv_heads
        self.q = nn.Linear(width, q_width, bias=False)
        self.k = nn.Linear(width, kv_width, bias=False)
        self.v = nn.Linear(width, kv_width, bias=False)
        self.out = nn.Linear(q_width, width, bias=False)

    def scale_queries(self, queries, position_ids):
        return queries

    @lpcd_gqa(window=lambda module: module.config.sliding_window)
    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        batch, length, _ = hidden_states.shape
        q, k, v = (
            projection(hidden_states).reshape(batch, length, -1, self.head_dim).transpose(1, 2)
            for projection in (self.q, self.k, self.v)
        )
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        q = self.scale_queries(q, kwargs.get("position_ids"))
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attend = self.config.attention_plan.kernel or eager_attn_forward
        result, weights = attend(
            self, q, k, v, attention_mask, scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            sliding_window=self.config.sliding_window, **kwargs,
        )
        return self.out(result.reshape(batch, length, -1)), weights


class MistralDecoderLayer(GradientCheckpointingLayer):
    attn_class = MistralAttn
    mlp_class = MistralMLP
    norm_class = MistralRMSNorm

    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = self.attn_class(config, layer_idx)
        self.mlp = self.mlp_class(config)
        self.input_layernorm = self.norm_class(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = self.norm_class(config.hidden_size, config.rms_norm_eps)

    @lpcd_residual_paths(sequential_residual_paths)
    def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None,
                use_cache=False, position_embeddings=None, **kwargs):
        attended, _ = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states), position_embeddings=position_embeddings,
            attention_mask=attention_mask, cache=cache, use_cache=use_cache, position_ids=position_ids, **kwargs,
        )
        residual = hidden_states + attended
        return residual + self.mlp(self.post_attn_layernorm(residual))


class MistralModelBase(NativeModelBase):
    config_class = MistralConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["MistralDecoderLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    _can_record_outputs = {"hidden_states": MistralDecoderLayer, "attentions": MistralAttn}


class MistralModel(MistralModelBase):
    layer_class = MistralDecoderLayer
    rotary_class = MistralRotaryEmbedding
    norm_class = MistralRMSNorm
    output_class = BaseModelOutputWithPast

    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(self.vocab, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(self.layer_class(config, idx) for idx in range(config.layers_hidden))
        self.norm = self.norm_class(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = self.rotary_class(config)
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, use_cache=None, **kwargs):
        if (inputs_embeds is None) == (input_ids is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        states = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            start = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(states.shape[1], device=states.device) + start).unsqueeze(0)
        make_mask = create_causal_mask if self.config.sliding_window is None else create_sliding_window_causal_mask
        mask = make_mask(self.config, states, attention_mask, cache, position_ids)
        rotary = self.rotary_emb(states, position_ids)
        for layer in self.layers:
            states = layer(states, attention_mask=mask, position_ids=position_ids, cache=cache,
                           use_cache=use_cache, position_embeddings=rotary, **kwargs)
        return self.output_class(last_hidden_state=self.norm(states), cache=cache if use_cache else None)


class MistralForCausalLM(MistralModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    decoder_final_norm = "norm"
    parallel_attn_mlp = False
    text_traits = PAGED_TEXT
    decoder_class = MistralModel

    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def __init__(self, config):
        super().__init__(config)
        self.model = self.decoder_class(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()

    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None,
                inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        output = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                            cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
        positions = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(output.last_hidden_state[:, positions])
        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab, **kwargs)
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=output.cache,
                                      hidden_states=output.hidden_states, attentions=output.attentions)


class MistralForSequenceClassification(GenericForSequenceClassification, MistralModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    decoder_class = MistralModel

    def __init__(self, config):
        MistralModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = self.decoder_class(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


class MistralForTokenClassification(GenericForTokenClassification, MistralModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    decoder_class = MistralModel

    def __init__(self, config):
        MistralModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = self.decoder_class(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=config.token_classification_bias)
        self.post_init()


class MistralForQuestionAnswering(GenericForQuestionAnswering, MistralModelBase):
    objective = Objective.QUESTION_ANSWERING
    decoder_class = MistralModel

    def __init__(self, config):
        MistralModelBase.__init__(self, config)
        self.model = self.decoder_class(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()
