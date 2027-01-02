# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OLMo 3 decoder with post-normalized residual branches."""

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
from ...rotary import PatternRotaryEmbedding
from ...runtime import (
    BaseModelOutputWithPast,
    DynamicCache,
    GenerationMixin,
    GenericForSequenceClassification,
    GradientCheckpointingLayer,
    capture_outputs,
    create_causal_mask,
    create_sliding_window_causal_mask,
    merge_with_config_defaults,
)
from ...runtime.parallel_plan import ParallelPlan
from ..auto import NativeModelBase
from ..causal_lm_forward import SlicedCausalLMForward
from ..decoder_forward import PostNormDecoderForward
from ..dense_attention import DenseGqaAttn
from ..dense_mlp import DenseDecoderMLP
from .configuration_olmo3 import Olmo3Config


class Olmo3RotaryEmbedding(PatternRotaryEmbedding):
    def __init__(self, config):
        super().__init__(config, layer_types=list(dict.fromkeys(config.layer_types)))


class Olmo3Attn(DenseGqaAttn):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.attention_type = config.layer_types[layer_idx]
        self.sliding_window = config.sliding_window if self.attention_type == "sliding_attention" else None
        self.q_norm = Olmo3RMSNorm(config.attn_heads * self.head_dim, config.rms_norm_eps)
        self.k_norm = Olmo3RMSNorm(config.kv_heads * self.head_dim, config.rms_norm_eps)

    @lpcd_gqa(norm_layout="flat")
    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        batch, length, _ = hidden_states.shape
        shape = (batch, length, -1, self.head_dim)
        q = self.q_norm(self.q(hidden_states)).reshape(shape).transpose(1, 2)
        k = self.k_norm(self.k(hidden_states)).reshape(shape).transpose(1, 2)
        v = self.v(hidden_states).reshape(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attn = self.config.attention_plan.kernel or eager_attn_forward
        kwargs["sliding_window"] = self.sliding_window
        context, weights = attn(self, q, k, v, attention_mask, scaling=self.scaling, dropout=self.attention_dropout if self.training else 0.0, **kwargs)
        return self.out(context.reshape(batch, length, -1)), weights


class Olmo3MLP(DenseDecoderMLP):
    pass


class Olmo3RMSNorm(LlamaRMSNorm):
    def forward(self, hidden_states):
        return rms_norm_with_float32_gain(hidden_states, self.weight, self.variance_epsilon)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Olmo3DecoderLayer(PostNormDecoderForward, GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Olmo3Attn(config, layer_idx)
        self.mlp = Olmo3MLP(config)
        self.post_attn_layernorm = Olmo3RMSNorm(self.hidden_size, config.rms_norm_eps)
        self.post_feedforward_layernorm = Olmo3RMSNorm(self.hidden_size, config.rms_norm_eps)


class Olmo3ModelBase(NativeModelBase):
    config_class = Olmo3Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    no_split_modules = ["Olmo3DecoderLayer"]
    attn_features = SDPA_FLEX | FLASH
    compile_traits = CompileTraits(fullgraph=True)
    _can_record_outputs = {"hidden_states": Olmo3DecoderLayer, "attentions": Olmo3Attn}

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Olmo3RotaryEmbedding):
            module.reset_frequencies()


class Olmo3Model(Olmo3ModelBase):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab = config.vocab
        self.token_embedding = nn.Embedding(self.vocab, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(Olmo3DecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = Olmo3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Olmo3RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds.")
        hidden = self.token_embedding(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            start = cache.get_seq_length() if cache is not None else 0
            position_ids = (torch.arange(hidden.size(1), device=hidden.device) + start).unsqueeze(0)
        layer_types = self.rotary_emb.layer_types
        masks = attention_mask
        if not isinstance(masks, dict):
            masks = {}
            for kind in layer_types:
                make_mask = create_sliding_window_causal_mask if kind == "sliding_attention" else create_causal_mask
                masks[kind] = make_mask(self.config, hidden, attention_mask, cache, position_ids)
        rotary = {kind: self.rotary_emb(hidden, position_ids, kind) for kind in layer_types}
        for layer in self.layers:
            kind = layer.self_attn.attention_type
            hidden = layer(hidden, attention_mask=masks[kind], position_ids=position_ids, cache=cache,
                           use_cache=use_cache, position_embeddings=rotary[kind], **kwargs)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(hidden), cache=cache)


class Olmo3ForCausalLM(SlicedCausalLMForward, Olmo3ModelBase, GenerationMixin):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.token_embedding.weight"}
    parallel_defaults = ParallelPlan.lm_head()

    def __init__(self, config):
        super().__init__(config)
        self.model = Olmo3Model(config)
        self.vocab = config.vocab
        self.lm_head = nn.Linear(config.hidden_size, config.vocab, bias=False)
        self.post_init()


class Olmo3ForSequenceClassification(GenericForSequenceClassification, Olmo3ModelBase):
    objective = Objective.SEQUENCE_CLASSIFICATION
    def __init__(self, config):
        Olmo3ModelBase.__init__(self, config)
        self.num_labels = config.labels
        self.model = Olmo3Model(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


__all__ = ["Olmo3ForCausalLM", "Olmo3ForSequenceClassification", "Olmo3Model", "Olmo3ModelBase"]
