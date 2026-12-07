# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PyTorch Llama inference with asymmetric AWQ GEMM projection weights."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .awq import awq_linear
from .dispatch import ContinuousBatcher, ContinuousDispatch


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _positive_float(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _rope_config(config):
    scaling = config.get("rope_parameters")
    if scaling is None:
        scaling = config.get("rope_scaling")
    if scaling is None:
        scaling = {}
    if not isinstance(scaling, dict):
        raise ValueError("Expected a single Llama rotary configuration")
    kind = scaling.get("rope_type", scaling.get("type", "default"))
    if "type" in scaling and scaling["type"] != kind:
        raise ValueError("Conflicting rotary type declarations")
    if kind not in ("default", "llama3"):
        raise ValueError(f"Unsupported rotary type {kind!r}")
    fields = {"type", "rope_type", "rope_theta", "partial_rotary_factor"}
    if kind == "llama3":
        fields.update(("factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings"))
    if scaling.keys() - fields:
        raise ValueError(f"Unsupported rotary fields {sorted(scaling.keys() - fields)}")
    if scaling.get("partial_rotary_factor", config.get("partial_rotary_factor", 1.0)) != 1:
        raise ValueError("Llama requires full-head rotary embeddings")
    rope = {
        "type": kind,
        "theta": _positive_float(scaling.get("rope_theta", config.get("rope_theta", 10000)), "rope_theta"),
    }
    if kind == "llama3":
        for name in ("factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings"):
            rope[name] = _positive_float(scaling.get(name), name)
        if rope["factor"] < 1 or rope["high_freq_factor"] <= rope["low_freq_factor"]:
            raise ValueError("Invalid Llama 3 rotary scaling factors")
    return rope


def _validate(config):
    if not isinstance(config, dict) or config.get("model_type") != "llama":
        raise ValueError("StandaloneLlama requires model_type='llama'")
    if config.get("architectures") and config["architectures"] != ["LlamaForCausalLM"]:
        raise ValueError("StandaloneLlama requires a LlamaForCausalLM checkpoint")
    if config.get("hidden_act", "silu") != "silu" or config.get("sliding_window") is not None:
        raise ValueError("StandaloneLlama requires SiLU and full causal attention")
    if (
        config.get("is_encoder_decoder")
        or config.get("rope_interleaved")
        or config.get("add_cross_attention")
        or config.get("use_qk_norm")
        or config.get("attention_logit_softcapping")
        or config.get("final_logit_softcapping")
    ):
        raise ValueError("Unsupported Llama decoder configuration")
    if config.get("pretraining_tp", 1) != 1:
        raise ValueError("StandaloneLlama requires pretraining_tp=1")
    for name in ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads", "vocab_size"):
        _positive_int(config.get(name), name)
    for name in ("attention_bias", "mlp_bias", "tie_word_embeddings"):
        if name in config and type(config[name]) is not bool:
            raise ValueError(f"{name} must be a boolean")
    hidden, heads = config["hidden_size"], config["num_attention_heads"]
    configured_kv = config.get("num_key_value_heads")
    kv_heads = _positive_int(heads if configured_kv is None else configured_kv, "num_key_value_heads")
    if heads % kv_heads:
        raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
    if config.get("head_dim") is None and hidden % heads:
        raise ValueError("hidden_size must be divisible by num_attention_heads without an explicit head_dim")
    head_dim = _positive_int(hidden // heads if config.get("head_dim") is None else config["head_dim"], "head_dim")
    if head_dim % 2:
        raise ValueError("head_dim must be even for rotary embeddings")
    if (
        config.get("layer_types") is not None
        and config["layer_types"] != ["full_attention"] * config["num_hidden_layers"]
    ):
        raise ValueError("StandaloneLlama supports full attention on every layer")
    _positive_float(config.get("rms_norm_eps", 1e-6), "rms_norm_eps")
    quant = config.get("quantization_config")
    if (
        not isinstance(quant, dict)
        or type(quant.get("bits")) is not int
        or quant["bits"] != 4
        or quant.get("sym", False)
        or quant.get("zero_point", True) is not True
    ):
        raise ValueError("StandaloneLlama requires asymmetric 4-bit AWQ with zero points")
    if not (quant.get("quant_method") or quant.get("method")):
        raise ValueError("The checkpoint must declare the AWQ quantization method")
    for name, expected in (
        ("quant_method", "awq"), ("method", "awq"), ("version", "gemm"),
        ("format", "gemm"), ("checkpoint_format", "gemm"),
    ):
        if name in quant and str(quant[name]).lower() != expected:
            raise ValueError(f"Unsupported AWQ {name}={quant[name]!r}")
    group = quant.get("group_size")
    if type(group) is not int or (group <= 0 and group != -1):
        raise ValueError("AWQ group_size must be positive or -1")
    return heads, kv_heads, head_dim, group, _rope_config(config)


class _AWQLinear(nn.Module):
    def __init__(self, in_features, out_features, group_size, bias):
        super().__init__()
        group = in_features if group_size == -1 else group_size
        if out_features % 8 or in_features % group:
            raise ValueError(
                f"Projection {in_features} x {out_features} cannot use this INT4 AWQ layout and group size"
            )
        self.group_size = group_size
        self.register_buffer("qweight", torch.empty(in_features, out_features // 8, dtype=torch.int32))
        self.register_buffer("qzeros", torch.empty(in_features // group, out_features // 8, dtype=torch.int32))
        self.register_buffer("scales", torch.empty(in_features // group, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x):
        return awq_linear(
            x, self.qweight, self.qzeros, self.scales, bits=4, group_size=self.group_size, bias=self.bias
        )


class _RMSNorm(nn.Module):
    def __init__(self, width, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, hidden):
        x = hidden.float()
        return self.weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)).to(hidden.dtype)


def _rotary(position_ids, head_dim, rope, dtype):
    exponent = torch.arange(0, head_dim, 2, device=position_ids.device, dtype=torch.float32) / head_dim
    inv = 1.0 / rope["theta"] ** exponent
    if rope["type"] == "llama3":
        # Interpolate original and scaled frequencies across the medium wavelength band.
        cycles = rope["original_max_position_embeddings"] * inv / (2 * math.pi)
        smooth = ((cycles - rope["low_freq_factor"]) / (rope["high_freq_factor"] - rope["low_freq_factor"])).clamp(
            0, 1
        )
        scaled = inv / rope["factor"]
        inv = scaled * (1 - smooth) + inv * smooth
    angles = position_ids.float()[..., None] * inv
    angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def _rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


class _Attention(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.index = index
        self.head_dim = head_dim
        self.repeats = heads // kv_heads
        width = config["hidden_size"]
        bias = config.get("attention_bias", False)
        self.q_proj = _AWQLinear(width, heads * head_dim, group, bias)
        self.k_proj = _AWQLinear(width, kv_heads * head_dim, group, bias)
        self.v_proj = _AWQLinear(width, kv_heads * head_dim, group, bias)
        self.o_proj = _AWQLinear(heads * head_dim, width, group, bias)

    def forward(self, x, rotations, mask, cache):
        shape = (*x.shape[:2], -1, self.head_dim)
        q = _rotate(self.q_proj(x).reshape(shape).transpose(1, 2), *rotations)
        k = _rotate(self.k_proj(x).reshape(shape).transpose(1, 2), *rotations)
        v = self.v_proj(x).reshape(shape).transpose(1, 2)
        if cache is not None:
            k, v = cache.update(k, v, self.index)
        if self.repeats != 1:
            k = k.repeat_interleave(self.repeats, dim=1)
            v = v.repeat_interleave(self.repeats, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=mask is None and q.shape[2] > 1)
        return self.o_proj(y.transpose(1, 2).reshape(*x.shape[:2], -1))


class _MLP(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        width, inner = config["hidden_size"], config["intermediate_size"]
        bias = config.get("mlp_bias", False)
        self.gate_proj = _AWQLinear(width, inner, group, bias)
        self.up_proj = _AWQLinear(width, inner, group, bias)
        self.down_proj = _AWQLinear(inner, width, group, bias)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _Layer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.self_attn = _Attention(config, index, heads, kv_heads, head_dim, group)
        self.mlp = _MLP(config, group)
        width, epsilon = config["hidden_size"], config.get("rms_norm_eps", 1e-6)
        self.input_layernorm = _RMSNorm(width, epsilon)
        self.post_attention_layernorm = _RMSNorm(width, epsilon)

    def forward(self, x, rotations, mask, cache):
        x = x + self.self_attn(self.input_layernorm(x), rotations, mask, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class _AppendCache:
    def __init__(self):
        self.layers = {}

    def get_seq_length(self):
        return self.layers[0][0].size(2) if self.layers else 0

    def update(self, key, value, index):
        if index in self.layers:
            old_key, old_value = self.layers[index]
            key = torch.cat((old_key, key), dim=2)
            value = torch.cat((old_value, value), dim=2)
        self.layers[index] = key, value
        return key, value


@dataclass
class _Output:
    logits: torch.Tensor
    cache: object


class StandaloneLlama(nn.Module):
    """Llama causal decoder accepting ordinary AWQ GEMM checkpoint tensor names."""

    def __init__(self, config: dict):
        super().__init__()
        heads, kv_heads, self.head_dim, group, self.rope = _validate(config)
        self.config = config.copy()
        self.model = nn.Module()
        width = config["hidden_size"]
        self.model.embed_tokens = nn.Embedding(config["vocab_size"], width)
        self.model.layers = nn.ModuleList(
            _Layer(config, i, heads, kv_heads, self.head_dim, group) for i in range(config["num_hidden_layers"])
        )
        self.model.norm = _RMSNorm(width, config.get("rms_norm_eps", 1e-6))
        self.lm_head = nn.Linear(width, config["vocab_size"], bias=False)
        self.tie_weights()
        self.eval()

    def tie_weights(self):
        if self.config.get("tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight

    @property
    def device(self):
        return self.model.embed_tokens.weight.device

    @property
    def dtype(self):
        return self.model.embed_tokens.weight.dtype

    def forward(self, input_ids, position_ids=None, attention_mask=None, cache=None, use_cache=False):
        if input_ids.ndim != 2 or not input_ids.size(1):
            raise ValueError("input_ids must be a nonempty matrix of token IDs")
        x = self.model.embed_tokens(input_ids)
        if use_cache and cache is None:
            cache = _AppendCache()
        offset = cache.get_seq_length() if cache is not None else 0
        length = input_ids.shape[1]
        timeline = torch.arange(length, device=x.device) + offset
        if position_ids is None:
            position_ids = timeline[None, :]
        if position_ids.ndim != 2 or position_ids.size(-1) != length or position_ids.size(0) not in (1, x.size(0)):
            raise ValueError("position_ids must match the input sequence and batch")
        rotations = _rotary(position_ids, self.head_dim, self.rope, x.dtype)
        mask = attention_mask
        if mask is None or mask.ndim == 2:
            if mask is not None and (mask.shape != (x.size(0), offset + length)):
                raise ValueError("2-D attention_mask must cover the current and all cached tokens")
            if mask is not None or (offset and length > 1):
                causal = torch.arange(offset + length, device=x.device) <= timeline[:, None]
                mask = causal if mask is None else causal & mask[:, None, None, :].bool()
        elif mask.ndim != 4:
            raise ValueError("attention_mask must be a 2-D padding mask or 4-D attention mask")
        for layer in self.model.layers:
            x = layer(x, rotations, mask, cache)
        return _Output(self.lm_head(self.model.norm(x)), cache)

    def continuous_dispatch(self, *, page_size=16, max_batch_size=8, max_prefix_pages=256):
        if self.training or self.device.type not in {"cuda", "cpu"}:
            raise ValueError("Continuous dispatch requires an evaluation-mode CPU or CUDA model")
        return ContinuousDispatch(
            self,
            device=self.device,
            dtype=self.dtype,
            vocab_size=self.config["vocab_size"],
            layer_count=len(self.model.layers),
            page_size=page_size,
            max_batch_size=max_batch_size,
            max_prefix_pages=max_prefix_pages,
        )

    def continuous_batcher(self, **kwargs):
        return ContinuousBatcher(self.continuous_dispatch(**kwargs))
