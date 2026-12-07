# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native PyTorch decoder and prediction heads for Exaone4."""

import torch
from torch import nn
from gptqmodel_torch.activations import ACT2FN
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_layers import GenericForQuestionAnswering, GenericForSequenceClassification, GenericForTokenClassification, GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from ..auto import NativePreTrainedModel
from .configuration_exaone4 import Exaone4Config


class Exaone4RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        values = hidden_states.float()
        scale = (values.square().mean(dim=-1, keepdim=True) + self.variance_epsilon).rsqrt()
        return self.weight * (values * scale).to(hidden_states.dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Exaone4RotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.rope_type = config.rope_parameters["rope_type"]
        self.original_max_seq_len = self.max_seq_len_cached = config.max_position_embeddings
        initialize = ROPE_INIT_FUNCTIONS.get(self.rope_type, self.compute_default_rope_parameters)
        frequencies, self.attention_scaling = initialize(config)
        self.register_buffer("inv_freq", frequencies, persistent=False)
        self.register_buffer("original_inv_freq", frequencies.clone(), persistent=False)

    @staticmethod
    def compute_default_rope_parameters(config, **kwargs):
        dimension = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        powers = torch.arange(0, dimension, 2, dtype=torch.float32, device=kwargs.get("device")) / dimension
        return (config.rope_parameters["rope_theta"] ** powers).reciprocal(), 1.0

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        angles = position_ids.float().unsqueeze(-1) * self.inv_freq.float()
        phase = torch.cat([angles, angles], dim=-1)
        return (phase.cos() * self.attention_scaling).to(x.dtype), (phase.sin() * self.attention_scaling).to(x.dtype)


def rotate_half(x):
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cosine = cos.unsqueeze(unsqueeze_dim)
    sine = sin.unsqueeze(unsqueeze_dim)
    return q * cosine + rotate_half(q) * sine, k * cosine + rotate_half(k) * sine


def repeat_kv(hidden_states, n_rep):
    return hidden_states if n_rep == 1 else hidden_states.repeat_interleave(n_rep, dim=1)


def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    keys = repeat_kv(key, module.num_key_value_groups)
    scores = (query @ keys.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype)
    weights = nn.functional.dropout(weights, p=dropout, training=module.training)
    context = weights @ repeat_kv(value, module.num_key_value_groups)
    return context.transpose(1, 2).contiguous(), weights


class Exaone4Attention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.scaling = self.head_dim ** -0.5
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.hidden_size = config.hidden_size
        self.sliding_window = config.sliding_window
        self.sliding_window_pattern = config.sliding_window_pattern
        self.is_sliding = config.layer_types[layer_idx] == "sliding_attention"
        self.is_causal = True
        self.attention_dropout = config.attention_dropout
        query_width = self.head_dim * config.num_attention_heads
        kv_width = self.head_dim * config.num_key_value_heads
        self.q_proj = nn.Linear(config.hidden_size, query_width, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=False)
        self.o_proj = nn.Linear(query_width, config.hidden_size, bias=False)
        self.q_norm = Exaone4RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = Exaone4RMSNorm(self.head_dim, config.rms_norm_eps)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        def project(linear):
            return linear(hidden_states).reshape(batch, length, -1, self.head_dim).transpose(1, 2)

        query = self.q_norm(project(self.q_proj))
        key = self.k_norm(project(self.k_proj))
        if self.is_sliding:
            query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        value = project(self.v_proj)
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = attend(self, query, key, value, attention_mask, scaling=self.scaling,
                                  sliding_window=self.sliding_window if self.is_sliding else None,
                                  dropout=self.attention_dropout if self.training else 0.0, **kwargs)
        return self.o_proj(context.reshape(batch, length, -1)), weights


class Exaone4MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Exaone4DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Exaone4Attention(config, layer_idx)
        self.mlp = Exaone4MLP(config)
        self.post_attention_layernorm = Exaone4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_feedforward_layernorm = Exaone4RMSNorm(config.hidden_size, config.rms_norm_eps)

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None, use_cache=False,
                position_embeddings=None, **kwargs):
        attended, _ = self.self_attn(hidden_states, position_embeddings=position_embeddings,
                                     attention_mask=attention_mask, cache=cache, position_ids=position_ids, **kwargs)
        residual = hidden_states + self.post_attention_layernorm(attended)
        return residual + self.post_feedforward_layernorm(self.mlp(residual))


class Exaone4PreTrainedModel(NativePreTrainedModel):
    config_class = Exaone4Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Exaone4DecoderLayer"]
    _supports_flash_attn = _supports_sdpa = _supports_flex_attn = True
    _supports_attention_backend = _can_compile_fullgraph = True
    _can_record_outputs = {"hidden_states": Exaone4DecoderLayer, "attentions": Exaone4Attention}


class Exaone4Model(Exaone4PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(self.vocab_size, config.hidden_size, padding_idx=self.padding_idx)
        self.layers = nn.ModuleList(Exaone4DecoderLayer(config, index) for index in range(config.num_hidden_layers))
        self.norm = Exaone4RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Exaone4RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        states = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(states.size(1), device=states.device).unsqueeze(0) + offset
        masks = attention_mask
        if not isinstance(masks, dict):
            mask_args = (self.config, states, attention_mask, cache, position_ids)
            builders = {"full_attention": create_causal_mask, "sliding_attention": create_sliding_window_causal_mask}
            masks = {kind: builders[kind](*mask_args) for kind in set(self.config.layer_types)}
        positions = self.rotary_emb(states, position_ids)
        for kind, layer in zip(self.config.layer_types, self.layers):
            states = layer(states, attention_mask=masks[kind], position_ids=position_ids, cache=cache,
                           use_cache=use_cache, position_embeddings=positions, **kwargs)
        return BaseModelOutputWithPast(last_hidden_state=self.norm(states), cache=cache)


class Exaone4ForCausalLM(Exaone4PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = Exaone4Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, self.vocab_size, bias=False)
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        output = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                            cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
        logits = self.lm_head(slice_logits_to_keep(output.last_hidden_state, logits_to_keep))
        loss = None if labels is None else self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size, **kwargs)
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=output.cache, hidden_states=output.hidden_states,
                                      attentions=output.attentions)


class Exaone4ForSequenceClassification(GenericForSequenceClassification, Exaone4PreTrainedModel):
    def __init__(self, config):
        Exaone4PreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.model = Exaone4Model(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


class Exaone4ForTokenClassification(GenericForTokenClassification, Exaone4PreTrainedModel):
    def __init__(self, config):
        Exaone4PreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.model = Exaone4Model(config)
        dropout = getattr(config, "classifier_dropout", None)
        if dropout is None:
            dropout = getattr(config, "hidden_dropout", None)
        self.dropout = nn.Dropout(0.1 if dropout is None else dropout)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=getattr(config, "token_classification_bias", True))
        self.post_init()


class Exaone4ForQuestionAnswering(GenericForQuestionAnswering, Exaone4PreTrainedModel):
    base_model_prefix = "transformer"

    def __init__(self, config):
        Exaone4PreTrainedModel.__init__(self, config)
        self.transformer = Exaone4Model(config)
        self.qa_outputs = nn.Linear(config.hidden_size, 2)
        self.post_init()


__all__ = ["Exaone4PreTrainedModel", "Exaone4Model", "Exaone4ForCausalLM", "Exaone4ForSequenceClassification",
           "Exaone4ForTokenClassification", "Exaone4ForQuestionAnswering"]
