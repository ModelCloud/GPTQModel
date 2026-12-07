# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Liquid hybrid convolutional and attention decoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils import can_return_tuple
from transformers.utils.deprecation import deprecate_kwarg
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from ..auto import NativePreTrainedModel
from ..gemma3.modeling_gemma3 import apply_rotary_pos_emb
from .configuration_lfm2 import Lfm2Config


def eager_attention_forward(module, q, k, v, attention_mask, scaling, dropout=0.0, **kwargs):
    def grouped(x):
        b, h, t, d = x.shape
        return x.unsqueeze(2).expand(b, h, module.num_key_value_groups, t, d).reshape(b, -1, t, d)

    scores = torch.matmul(q, grouped(k).transpose(-1, -2)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = F.dropout(scores.softmax(dim=-1, dtype=torch.float32).to(q.dtype), p=dropout, training=module.training)
    return (weights @ grouped(v)).transpose(1, 2).contiguous(), weights


class Lfm2RMSNorm(nn.RMSNorm):
    def forward(self, x):
        y = x.float()
        return self.weight * (y * (y.square().mean(-1, keepdim=True) + self.eps).rsqrt()).to(x.dtype)


class Lfm2MLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = c.hidden_size
        width = c.intermediate_size
        if getattr(c, "block_auto_adjust_ff_dim", False):
            width = int(int(2 * width / 3) * c.block_ffn_dim_multiplier)
            width = math.ceil(width / c.block_multiple_of) * c.block_multiple_of
        self.w1 = nn.Linear(h, width, bias=False)
        self.w3 = nn.Linear(h, width, bias=False)
        self.w2 = nn.Linear(width, h, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Lfm2ShortConv(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        self.layer_idx = index
        h = c.hidden_size
        self.kernel_size = c.conv_L_cache
        self.conv = nn.Conv1d(h, h, self.kernel_size, groups=h, padding=self.kernel_size - 1, bias=c.conv_bias)
        self.in_proj = nn.Linear(h, h * 3, bias=c.conv_bias)
        self.out_proj = nn.Linear(h, h, bias=c.conv_bias)

    def forward(self, x, attention_mask=None, cache=None, **kwargs):
        if attention_mask is not None:
            x = x * attention_mask[:, -x.size(1) :, None].to(x.dtype)
        b, c, v = self.in_proj(x).transpose(1, 2).chunk(3, 1)
        data = b * v
        if attention_mask is not None:
            data = data * attention_mask[:, None, -x.size(1) :].to(data.dtype)
        if cache is not None:
            data = cache.update_conv_state(data, self.layer_idx, conv_kernel_size=self.kernel_size)
        filtered = self.conv(data)[..., : data.size(-1)][..., -x.size(1) :]
        return self.out_proj((c * filtered).transpose(1, 2))


class Lfm2Attention(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        self.config = c
        self.layer_idx = index
        self.head_dim = getattr(c, "head_dim", c.hidden_size // c.num_attention_heads)
        h = c.hidden_size
        heads = getattr(c, "num_attention_heads_per_layer", None)
        heads = heads[index] if heads is not None else c.num_attention_heads
        q = heads * self.head_dim
        kv = c.num_key_value_heads * self.head_dim
        self.num_key_value_groups = heads // c.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.is_causal = True
        self.sliding_window = (
            getattr(c, "sliding_window", None) if c.layer_types[index] == "sliding_attention" else None
        )
        self.modern = c.model_type in ("lfm3", "laguna")
        bias = getattr(c, "attention_bias", False)
        self.q_proj = nn.Linear(h, q, bias=bias)
        self.k_proj = nn.Linear(h, kv, bias=bias)
        self.v_proj = nn.Linear(h, kv, bias=bias)
        setattr(self, "o_proj" if self.modern else "out_proj", nn.Linear(q, h, bias=bias))
        for letter in ("q", "k"):
            setattr(
                self,
                letter + ("_norm" if self.modern else "_layernorm"),
                Lfm2RMSNorm(self.head_dim, eps=getattr(c, "norm_eps", getattr(c, "rms_norm_eps", None))),
            )
        if getattr(c, "use_attention_gate", getattr(c, "gating", False)):
            self.element_gate = getattr(c, "gating", None) == "per-element"
            self.g_proj = nn.Linear(h, q if self.element_gate else heads, bias=False)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        x = hidden_states

        def project(linear):
            return linear(x).view(*x.shape[:2], -1, self.head_dim).transpose(1, 2)

        q = getattr(self, "q_norm" if self.modern else "q_layernorm")(project(self.q_proj))
        k = getattr(self, "k_norm" if self.modern else "k_layernorm")(project(self.k_proj))
        if position_embeddings is None:
            positions = kwargs.get("position_ids")
            if positions is None:
                positions = torch.arange(x.shape[1], device=x.device)[None]
            rotary = Lfm2RotaryEmbedding(self.config).to(x.device)
            position_embeddings = rotary(x, positions, self.config.layer_types[self.layer_idx])
        rotary_width = position_embeddings[0].shape[-1]
        qr, kr = apply_rotary_pos_emb(q[..., :rotary_width], k[..., :rotary_width], *position_embeddings)
        q = torch.cat((qr, q[..., rotary_width:]), dim=-1) if rotary_width < q.size(-1) else qr
        k = torch.cat((kr, k[..., rotary_width:]), dim=-1) if rotary_width < k.size(-1) else kr
        v = project(self.v_proj)
        q, k = q.to(v.dtype), k.to(v.dtype)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        fn = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        y, attn = fn(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            sliding_window=kwargs.pop("sliding_window", self.sliding_window),
            dropout=getattr(self.config, "attention_dropout", 0.0) if self.training else 0.0,
            **kwargs,
        )
        if hasattr(self, "g_proj"):
            gate = self.g_proj(x)
            gate = F.softplus(gate) if self.config.model_type == "laguna" else gate.sigmoid()
            y = y * (gate.view_as(y) if self.element_gate else gate.unsqueeze(-1))
        return getattr(self, "o_proj" if self.modern else "out_proj")(y.reshape(*x.shape[:2], -1)), attn


class Lfm2DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, c, index):
        super().__init__()
        self.is_attention_layer = c.layer_types[index] != "conv"
        if not self.is_attention_layer:
            self.conv = Lfm2ShortConv(c, index)
        else:
            self.self_attn = Lfm2Attention(c, index)
        self.feed_forward = self.make_ffn(c, index)
        self.operator_norm = Lfm2RMSNorm(c.hidden_size, eps=c.norm_eps)
        self.ffn_norm = Lfm2RMSNorm(c.hidden_size, eps=c.norm_eps)
        if getattr(c, "use_sandwich_norm", False):
            self.post_operator_norm = Lfm2RMSNorm(c.hidden_size, eps=c.norm_eps)
            self.post_ffn_norm = Lfm2RMSNorm(c.hidden_size, eps=c.norm_eps)

    def make_ffn(self, c, index):
        return Lfm2MLP(c)

    def forward(self, x, attention_mask=None, position_embeddings=None, cache=None, **kwargs):
        y = self.operator_norm(x)
        if hasattr(self, "conv"):
            y = self.conv(y, attention_mask=attention_mask, cache=cache)
        else:
            y = self.self_attn(y, position_embeddings, attention_mask, cache=cache, **kwargs)[0]
        x = x + (self.post_operator_norm(y) if hasattr(self, "post_operator_norm") else y)
        y = self.feed_forward(self.ffn_norm(x))
        return x + (self.post_ffn_norm(y) if hasattr(self, "post_ffn_norm") else y)


class Lfm2RotaryEmbedding(nn.Module):
    output_dtype = None

    def __init__(self, c):
        super().__init__()
        self.config = c
        self.labels = [kind for kind in c.rope_parameters if isinstance(c.rope_parameters[kind], dict)] or [None]
        for kind in self.labels:
            freqs, scale = self.frequencies(kind, torch.device("cpu"))
            prefix = kind + "_" if kind else ""
            for name in ("inv_freq", "original_inv_freq"):
                self.register_buffer(prefix + name, freqs.clone(), persistent=False)
            setattr(self, prefix + "scale", scale)

    def frequencies(self, kind, device=None, seq_len=None):
        c = self.config
        props = c.rope_parameters
        label = kind if kind in props else None
        props = props[label] if label else props
        if props["rope_type"] == "default":
            dim = getattr(c, "head_dim", c.hidden_size // c.num_attention_heads)
            dim = int(dim * props.get("partial_rotary_factor", 1.0))
            frequencies = (props["rope_theta"] ** (torch.arange(0, dim, 2, device=device).float() / dim)).reciprocal()
            scale = 1
        else:
            with torch.device(device or "cpu"):
                frequencies, scale = ROPE_INIT_FUNCTIONS[props["rope_type"]](
                    c, device=device, layer_type=label, seq_len=seq_len
                )
        return frequencies, scale

    def forward(self, x, position_ids, layer_type=None):
        label = layer_type if layer_type in self.labels else None
        prefix = label + "_" if label else ""
        frequencies = getattr(self, prefix + "inv_freq")
        if frequencies.is_meta:
            for kind in self.labels:
                stem = kind + "_" if kind else ""
                freq, _ = self.frequencies(kind, x.device)
                setattr(self, stem + "inv_freq", freq)
                setattr(self, stem + "original_inv_freq", freq.clone())
            frequencies = getattr(self, prefix + "inv_freq")
        scale = getattr(self, prefix + "scale")
        angles = position_ids.float().unsqueeze(-1) * frequencies
        angles = torch.cat((angles, angles), dim=-1)
        dtype = self.output_dtype or x.dtype
        return (angles.cos() * scale).to(dtype), (angles.sin() * scale).to(dtype)


class Lfm2PreTrainedModel(NativePreTrainedModel):
    config_class = Lfm2Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_sdpa = _supports_flash_attn = _supports_flex_attn = True

    def _init_weights(self, module):
        if isinstance(module, Lfm2RotaryEmbedding):
            for label in module.labels:
                prefix = label + "_" if label else ""
                target = getattr(module, prefix + "inv_freq")
                freq, _ = module.frequencies(label, target.device)
                target.copy_(freq)
                getattr(module, prefix + "original_inv_freq").copy_(freq)
        else:
            super()._init_weights(module)

    _no_split_modules = ["Lfm2DecoderLayer"]
    _can_record_outputs = {"hidden_states": Lfm2DecoderLayer, "attentions": Lfm2Attention}


class Lfm2Model(Lfm2PreTrainedModel):
    rotary_class = Lfm2RotaryEmbedding
    layer_class = Lfm2DecoderLayer
    output_class = BaseModelOutputWithPast
    norm_name = "embedding_norm"

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(self.layer_class(config, i) for i in range(config.num_hidden_layers))
        self.rotary_emb = self.rotary_class(config)
        setattr(
            self,
            self.norm_name,
            Lfm2RMSNorm(config.hidden_size, eps=getattr(config, "norm_eps", getattr(config, "rms_norm_eps", None))),
        )
        self.gradient_checkpointing = False
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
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
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        x = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if cache is None and use_cache:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            offset = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(x.shape[1], device=x.device)[None] + offset
        masks = attention_mask
        if not isinstance(masks, dict):
            masks = {}
            for kind in set(self.config.layer_types):
                if kind == "conv":
                    masks[kind] = attention_mask
                else:
                    builder = create_sliding_window_causal_mask if kind == "sliding_attention" else create_causal_mask
                    masks[kind] = builder(self.config, x, attention_mask, cache, position_ids)
        positions = {kind: self.rotary_emb(x, position_ids, kind) for kind in masks if kind != "conv"}
        for kind, layer in zip(self.config.layer_types, self.layers):
            x = layer(
                x,
                attention_mask=masks[kind],
                cache=cache,
                position_embeddings=positions.get(kind),
                position_ids=position_ids,
                **kwargs,
            )
        return self.output_class(last_hidden_state=getattr(self, self.norm_name)(x), cache=cache)


class Lfm2ForCausalLM(Lfm2PreTrainedModel, GenerationMixin):
    model_class = Lfm2Model
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = self.model_class(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @deprecate_kwarg("past_key_values", "5.30", new_name="cache")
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
        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(out.last_hidden_state, logits_to_keep))
        loss = (
            self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)
            if labels is not None
            else None
        )
        return self.make_output(out, loss, logits, attention_mask)

    def make_output(self, out, loss, logits, attention_mask):
        return CausalLMOutputWithPast(
            loss=loss, logits=logits, cache=out.cache, hidden_states=out.hidden_states, attentions=out.attentions
        )


__all__ = ["Lfm2ForCausalLM", "Lfm2Model", "Lfm2PreTrainedModel"]
