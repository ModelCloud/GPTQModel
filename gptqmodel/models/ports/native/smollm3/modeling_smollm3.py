# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch decoder and prediction heads for SmolLM3 checkpoints."""

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits, Objective
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...residual_paths import lpcd_gqa
from ...runtime import (
    BaseModelOutputWithPast,
    DynamicCache,
    GenerationMixin,
    GenericForQuestionAnswering,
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
from ..causal_lm_forward import IndexedCausalLMForward
from ..decoder_forward import PreNormDecoderForward
from ..dense_attention import DenseGqaAttn
from ..llama.modeling_llama import LlamaMLP as SmolLM3MLP
from ..llama.modeling_llama import LlamaRMSNorm as SmolLM3RMSNorm
from ..llama.modeling_llama import LlamaRotaryEmbedding as SmolLM3RotaryEmbedding
from ..llama.modeling_llama import apply_rotary_pos_emb, eager_attn_forward
from .configuration_smollm3 import SmolLM3Config


class SmolLM3Attn(DenseGqaAttn):

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.rotary_enabled = bool(config.no_rope_layers[layer_idx])
        self.mask_kind = config.layer_types[layer_idx]
        self.window = config.sliding_window if self.mask_kind == "sliding_attention" else None

    @lpcd_gqa(rotary_enabled=lambda module: module.rotary_enabled, window=lambda module: module.window)
    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]

        def project(linear):
            projected = linear(hidden_states)
            return projected.reshape(batch, length, -1, self.head_dim).transpose(1, 2)

        query, key = project(self.q), project(self.k)
        if self.rotary_enabled:
            query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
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
            sliding_window=self.window,
            **kwargs,
        )
        return self.out(context.reshape(batch, length, -1)), weights


class SmolLM3DecoderLayer(PreNormDecoderForward, GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = SmolLM3Attn(config, layer_idx)
        self.mlp = SmolLM3MLP(config)
        self.input_layernorm = SmolLM3RMSNorm(self.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = SmolLM3RMSNorm(self.hidden_size, config.rms_norm_eps)


class SmolLM3ModelBase(NativeModelBase):
    config_class = SmolLM3Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["SmolLM3DecoderLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    _can_record_outputs = {"hidden_states": SmolLM3DecoderLayer, "attentions": SmolLM3Attn}


class SmolLM3Model(SmolLM3ModelBase):
    def __init__(self, config):
        super().__init__(config)
        if len(config.no_rope_layers) != config.layers_hidden or len(config.layer_types) != config.layers_hidden:
            raise ValueError("Expected one mask and rotary setting per layer")
        self.mask_kinds = tuple(config.layer_types)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(self.vocab, config.hidden_size, padding_idx=self.padding_idx)
        self.layers = nn.ModuleList(SmolLM3DecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = SmolLM3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = SmolLM3RotaryEmbedding(config)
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
        if (inputs_embeds is None) == (input_ids is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        hidden = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(hidden.size(1), device=hidden.device) + offset).unsqueeze(0)
        if isinstance(attention_mask, dict):
            masks = attention_mask
        else:
            masks = {"full_attention": create_causal_mask(self.config, hidden, attention_mask, cache, position_ids)}
            if "sliding_attention" in self.mask_kinds:
                masks["sliding_attention"] = create_sliding_window_causal_mask(
                    self.config, hidden, attention_mask, cache, position_ids
                )
        rotary = self.rotary_emb(hidden, position_ids)
        for layer, kind in zip(self.layers, self.mask_kinds, strict=True):
            hidden = layer(
                hidden,
                attention_mask=masks[kind],
                cache=cache,
                position_ids=position_ids,
                position_embeddings=rotary,
                use_cache=use_cache,
                **kwargs,
            )
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden), cache=cache)


class SmolLM3ForCausalLM(IndexedCausalLMForward, SmolLM3ModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def __init__(self, config):
        super().__init__(config)
        self.model = SmolLM3Model(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, self.vocab, bias=False)
        self.post_init()


class SmolLM3ForSequenceClassification(GenericForSequenceClassification, SmolLM3ModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        SmolLM3ModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = SmolLM3Model(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


class SmolLM3ForQuestionAnswering(GenericForQuestionAnswering, SmolLM3ModelBase):
    objective = Objective.QUESTION_ANSWERING
    base_model_prefix = "transformer"

    def __init__(self, config):
        SmolLM3ModelBase.__init__(self, config)
        self.transformer = SmolLM3Model(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()


class SmolLM3ForTokenClassification(GenericForTokenClassification, SmolLM3ModelBase):
    objective = Objective.TOKEN_CLASSIFICATION
    def __init__(self, config):
        SmolLM3ModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = SmolLM3Model(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.score = nn.Linear(
            config.hidden_size, self.num_labels, bias=config.token_classification_bias
        )
        self.post_init()


__all__ = [
    "SmolLM3Model",
    "SmolLM3ModelBase",
    "SmolLM3ForCausalLM",
    "SmolLM3ForSequenceClassification",
    "SmolLM3ForQuestionAnswering",
    "SmolLM3ForTokenClassification",
]
