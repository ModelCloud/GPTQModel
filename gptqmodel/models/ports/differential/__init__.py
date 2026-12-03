# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Differential attention and BitNet dense-weight decoders."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from ..native.llama.configuration_llama import LlamaConfig
from ..native.llama.modeling_llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaMLP,
    LlamaModel,
    LlamaPreTrainedModel,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
    repeat_kv,
)


class DiffLlamaConfig(LlamaConfig):
    model_type = "diffllama"
    hidden_size: int = 2048
    intermediate_size: int = 8192
    num_hidden_layers: int = 16
    rms_norm_eps: float = 1e-5
    lambda_std_dev: float = 0.1


class BitNetConfig(LlamaConfig):
    model_type = "bitnet"
    vocab_size: int = 128256
    hidden_size: int = 2560
    intermediate_size: int = 6912
    num_hidden_layers: int = 30
    num_attention_heads: int = 20
    num_key_value_heads: int = 5
    hidden_act: str = "relu2"
    rms_norm_eps: float = 1e-5
    bos_token_id: int | None = 128000
    eos_token_id: int | list[int] | None = 128001
    default_theta = 500000.0
    bitnet_online: bool = False

    def __post_init__(self, **kwargs):
        metadata = kwargs.get("quantization_config")
        if isinstance(metadata, dict) and metadata.get("quant_method") == "bitnet":
            if (metadata.get("quantization_mode") != "online" or metadata.get("linear_class") != "autobitlinear"
                    or metadata.get("modules_to_not_convert") or metadata.get("use_rms_norm")):
                raise ValueError("PTQ of a BitNet source requires dense online AutoBitLinear weights.")
            self.bitnet_online = True
            kwargs.pop("quantization_config")
        super().__post_init__(**kwargs)


def ternary_weights(weight):
    scale = weight.float().abs().mean().clamp_min(1e-5).reciprocal()
    return ((weight.float() * scale).round().clamp(-1, 1) / scale).to(weight.dtype)


def bitnet_input(x, online):
    if not online:
        return x
    value = x.float()
    scale = 127 / value.abs().amax(-1, keepdim=True).clamp_min(1e-5)
    rounded = ((value * scale).round().clamp(-128, 127) / scale).to(x.dtype)
    return x + (rounded - x).detach() if torch.is_grad_enabled() and x.requires_grad else rounded


def bitnet_linear(layer, x, online):
    if not online or not isinstance(layer, nn.Linear) or getattr(layer, "_bitnet_prepared", False):
        return layer(x)
    rounded = ternary_weights(layer.weight)
    if torch.is_grad_enabled() and layer.weight.requires_grad:
        rounded = layer.weight + (rounded - layer.weight).detach()
    return F.linear(x, rounded, layer.bias)


class DifferentialAttention(LlamaAttention):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * layer_idx)
        for name in ("lambda_q1", "lambda_k1", "lambda_q2", "lambda_k2"):
            setattr(self, name, nn.Parameter(torch.randn(self.head_dim) * config.lambda_std_dev))

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        shape = (batch, length, -1, self.head_dim)
        q = self.q_proj(hidden_states).view(shape).transpose(1, 2)
        k = self.k_proj(hidden_states).view(shape).transpose(1, 2)
        v = self.v_proj(hidden_states).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        k = repeat_kv(k, self.num_key_value_groups)
        v = repeat_kv(v, self.num_key_value_groups)
        scale = ((self.lambda_q1.float() * self.lambda_k1.float()).sum().exp()
                 - (self.lambda_q2.float() * self.lambda_k2.float()).sum().exp()).to(q.dtype) + self.lambda_init
        values = torch.cat(v.chunk(2, dim=1), dim=-1)
        if self.config._attn_implementation == "sdpa":
            # Both maps use the same two value heads. Dispatch each to SDPA so
            # long prefills can use a memory-efficient kernel.
            q1, q2 = q.chunk(2, dim=1)
            k1, k2 = k.chunk(2, dim=1)
            causal = attention_mask is None and length > 1
            p = self.attention_dropout if self.training else 0.0
            context = F.scaled_dot_product_attention(q1, k1, values, attn_mask=attention_mask, dropout_p=p, is_causal=causal)
            context -= scale * F.scaled_dot_product_attention(q2, k2, values, attn_mask=attention_mask, dropout_p=p, is_causal=causal)
            probs = None
        else:
            context, probs = self._eager_maps(q, k, values, scale, attention_mask)
        context = F.rms_norm(context.float(), (2 * self.head_dim,), eps=self.config.rms_norm_eps).to(q.dtype)
        context = context.transpose(1, 2).reshape(batch, length, -1) * (1 - self.lambda_init)
        return self.o_proj(context), probs

    def _eager_maps(self, q, k, values, scale, attention_mask):
        length = q.shape[2]
        scores = (q @ k.transpose(-2, -1)) * self.scaling
        if attention_mask is not None:
            if attention_mask.dtype == torch.bool:
                scores = scores.masked_fill(~attention_mask, float("-inf"))
            else:
                scores = scores + attention_mask
        elif length > 1:
            causal = torch.ones((length, k.shape[2]), device=q.device, dtype=torch.bool).tril(k.shape[2] - length)
            scores = scores.masked_fill(~causal, float("-inf"))
        probs = scores.float().softmax(-1).nan_to_num().to(q.dtype)
        probs = F.dropout(probs, p=self.attention_dropout, training=self.training)
        first, second = probs.chunk(2, dim=1)
        return (first - scale * second) @ values, probs


class BitNetMLP(LlamaMLP):
    def __init__(self, config):
        super().__init__(config)
        self.online = config.bitnet_online
        self.ffn_sub_norm = LlamaRMSNorm(config.intermediate_size, config.rms_norm_eps)

    def forward(self, x):
        x = bitnet_input(x, self.online)
        x = self.act_fn(bitnet_linear(self.gate_proj, x, self.online)) * bitnet_linear(self.up_proj, x, self.online)
        return bitnet_linear(self.down_proj, bitnet_input(self.ffn_sub_norm(x), self.online), self.online)


class BitNetAttention(LlamaAttention):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.online = config.bitnet_online
        self.attn_sub_norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        shape = (batch, length, -1, self.head_dim)
        x = bitnet_input(hidden_states, self.online)
        q = bitnet_linear(self.q_proj, x, self.online).view(shape).transpose(1, 2)
        k = bitnet_linear(self.k_proj, x, self.online).view(shape).transpose(1, 2)
        v = bitnet_linear(self.v_proj, x, self.online).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        context, weights = attention(self, q, k, v, attention_mask, scaling=self.scaling,
                                     dropout=self.attention_dropout if self.training else 0.0, **kwargs)
        x = bitnet_input(self.attn_sub_norm(context.reshape(batch, length, -1)), self.online)
        return bitnet_linear(self.o_proj, x, self.online), weights


class DecoderBlock(GradientCheckpointingLayer):
    forward = LlamaDecoderLayer.forward

    def __init__(self, config, index, attention, mlp):
        super().__init__()
        self.self_attn = attention(config, index)
        self.mlp = mlp(config)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)


class DiffLlamaModel(LlamaPreTrainedModel):
    forward = LlamaModel.forward
    config_class = DiffLlamaConfig
    _supports_flash_attn = False
    _supports_flex_attn = False
    attention = DifferentialAttention
    mlp = LlamaMLP
    _no_split_modules = ["DecoderBlock"]

    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(DecoderBlock(config, i, self.attention, self.mlp) for i in range(config.num_hidden_layers))
        self.norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config)
        self.gradient_checkpointing = False
        self.post_init()


class BitNetModel(DiffLlamaModel):
    config_class = BitNetConfig
    attention = BitNetAttention
    mlp = BitNetMLP


class DiffLlamaForCausalLM(LlamaPreTrainedModel, GenerationMixin):
    forward = LlamaForCausalLM.forward
    _tied_weights_keys = LlamaForCausalLM._tied_weights_keys
    _tp_plan = LlamaForCausalLM._tp_plan
    _pp_plan = LlamaForCausalLM._pp_plan
    config_class = DiffLlamaConfig
    _supports_flash_attn = False
    _supports_flex_attn = False
    backbone = DiffLlamaModel
    _no_split_modules = ["DecoderBlock"]

    def __init__(self, config):
        super().__init__(config)
        self.model = self.backbone(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()


class BitNetForCausalLM(DiffLlamaForCausalLM):
    config_class = BitNetConfig
    backbone = BitNetModel
