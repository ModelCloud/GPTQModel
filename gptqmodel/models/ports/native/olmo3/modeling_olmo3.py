# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OLMo 3 decoder with post-normalized residual branches."""

import torch
from torch import nn
from gptqmodel_torch.activations import ACT2FN
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_layers import GenericForSequenceClassification, GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from ..auto import NativePreTrainedModel
from .configuration_olmo3 import Olmo3Config


class Olmo3RotaryEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.original_max_seq_len = self.max_seq_len_cached = config.max_position_embeddings
        self.layer_types = list(dict.fromkeys(config.layer_types))
        self.rope_type = {kind: config.rope_parameters[kind]["rope_type"] for kind in self.layer_types}
        for kind in self.layer_types:
            freq, scale = self.parameters_for_layer(kind)
            self.register_buffer(f"{kind}_inv_freq", freq, persistent=False)
            self.register_buffer(f"{kind}_original_inv_freq", freq.clone(), persistent=False)
            setattr(self, f"{kind}_attention_scaling", scale)

    def parameters_for_layer(self, layer_type):
        initialize = ROPE_INIT_FUNCTIONS.get(self.rope_type[layer_type], self.compute_default_rope_parameters)
        return initialize(self.config, layer_type=layer_type)

    @staticmethod
    def compute_default_rope_parameters(config, layer_type=None, **kwargs):
        width = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        powers = torch.arange(0, width, 2, dtype=torch.float32, device=kwargs.get("device"))
        return 1 / (config.rope_parameters[layer_type]["rope_theta"] ** (powers / width)), 1.0

    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids, layer_type):
        angles = position_ids.float().unsqueeze(-1) * getattr(self, f"{layer_type}_inv_freq").float()
        phase = torch.cat((angles, angles), dim=-1)
        scale = getattr(self, f"{layer_type}_attention_scaling")
        return phase.cos() * scale, phase.sin() * scale


def rotate_half(x):
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
    return (q * cos + rotate_half(q) * sin).to(q.dtype), (k * cos + rotate_half(k) * sin).to(k.dtype)


def repeat_kv(hidden_states, n_rep):
    return hidden_states.repeat_interleave(n_rep, dim=1) if n_rep != 1 else hidden_states


def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    key = repeat_kv(key, module.num_key_value_groups)
    value = repeat_kv(value, module.num_key_value_groups)
    scores = (query @ key.transpose(-2, -1)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype)
    weights = nn.functional.dropout(weights, dropout, training=module.training)
    return (weights @ value).transpose(1, 2).contiguous(), weights


class Olmo3Attention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.scaling = self.head_dim ** -0.5
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.attention_dropout = config.attention_dropout
        self.attention_type = config.layer_types[layer_idx]
        self.sliding_window = config.sliding_window if self.attention_type == "sliding_attention" else None
        self.is_causal = True
        query_width = config.num_attention_heads * self.head_dim
        kv_width = config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(config.hidden_size, query_width, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_width, bias=config.attention_bias)
        self.o_proj = nn.Linear(query_width, config.hidden_size, bias=config.attention_bias)

        self.q_norm = Olmo3RMSNorm(query_width, config.rms_norm_eps)
        self.k_norm = Olmo3RMSNorm(kv_width, config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        batch, length, _ = hidden_states.shape
        shape = (batch, length, -1, self.head_dim)
        q = self.q_norm(self.q_proj(hidden_states)).reshape(shape).transpose(1, 2)
        k = self.k_norm(self.k_proj(hidden_states)).reshape(shape).transpose(1, 2)
        v = self.v_proj(hidden_states).reshape(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        kwargs["sliding_window"] = self.sliding_window
        context, weights = attention(self, q, k, v, attention_mask, scaling=self.scaling, dropout=self.attention_dropout if self.training else 0.0, **kwargs)
        return self.o_proj(context.reshape(batch, length, -1)), weights


class Olmo3MLP(nn.Module):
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


class Olmo3RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        values = hidden_states.float()
        inverse_rms = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (values * inverse_rms * self.weight).to(hidden_states.dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Olmo3DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Olmo3Attention(config, layer_idx)
        self.mlp = Olmo3MLP(config)
        self.post_attention_layernorm = Olmo3RMSNorm(self.hidden_size, config.rms_norm_eps)
        self.post_feedforward_layernorm = Olmo3RMSNorm(self.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, cache=None, use_cache=False,
                position_embeddings=None, **kwargs):
        update, _ = self.self_attn(hidden_states, position_embeddings=position_embeddings,
                                   attention_mask=attention_mask, cache=cache, position_ids=position_ids, **kwargs)
        hidden_states = hidden_states + self.post_attention_layernorm(update)
        return hidden_states + self.post_feedforward_layernorm(self.mlp(hidden_states))


class Olmo3PreTrainedModel(NativePreTrainedModel):
    config_class = Olmo3Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Olmo3DecoderLayer"]
    _supports_flash_attn = _supports_sdpa = _supports_flex_attn = True
    _can_compile_fullgraph = _supports_attention_backend = True
    _can_record_outputs = {"hidden_states": Olmo3DecoderLayer, "attentions": Olmo3Attention}

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Olmo3RotaryEmbedding):
            for kind in module.layer_types:
                freq, scale = module.parameters_for_layer(kind)
                getattr(module, f"{kind}_inv_freq").copy_(freq)
                getattr(module, f"{kind}_original_inv_freq").copy_(freq)
                setattr(module, f"{kind}_attention_scaling", scale)


class Olmo3Model(Olmo3PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(self.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(Olmo3DecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = Olmo3RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Olmo3RotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.28", new_name="cache")
    @merge_with_config_defaults
    @capture_outputs
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                use_cache=None, **kwargs):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds.")
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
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


class Olmo3ForCausalLM(Olmo3PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}
    _fsdp_plan = {"lm_head": "keep_full_weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = Olmo3Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.28", new_name="cache")
    @can_return_tuple
    def forward(self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        output = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                            cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
        logits = self.lm_head(slice_logits_to_keep(output.last_hidden_state, logits_to_keep))
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab_size, **kwargs) if labels is not None else None
        return CausalLMOutputWithPast(loss=loss, logits=logits, cache=output.cache,
                                      hidden_states=output.hidden_states, attentions=output.attentions)


class Olmo3ForSequenceClassification(GenericForSequenceClassification, Olmo3PreTrainedModel):
    def __init__(self, config):
        Olmo3PreTrainedModel.__init__(self, config)
        self.num_labels = config.num_labels
        self.model = Olmo3Model(config)
        self.score = nn.Linear(config.hidden_size, self.num_labels, bias=False)
        self.post_init()


__all__ = ["Olmo3ForCausalLM", "Olmo3ForSequenceClassification", "Olmo3Model", "Olmo3PreTrainedModel"]
