# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared hyperconnections and prompt-dependent token embeddings for Qwen4."""

import math

import torch
from torch import nn
from transformers import initialization as init

from ._qwen_delta import GatedDeltaNet, GatedRMSNorm, OffsetRMSNorm
from ._qwen_hybrid import HybridMoE, HybridMultimodalRotaryEmbedding, HybridPreTrainedModel
from .qwen2.modeling_qwen2 import eager_attention_forward, rotate_half
from .qwen2_moe.modeling_qwen2_moe import Qwen2MoeMLP
from .qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
from .qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts
from .qwen3_moe.modeling_qwen3_moe import Qwen3MoeTopKRouter
from .qwen3_moe.modeling_qwen3_moe import load_balancing_loss_func
from .qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig, Qwen4ExpVisionConfig


class Qwen4ExpTextMLP(Qwen2MoeMLP):
    pass


class Qwen4ExpTextExperts(Qwen3MoeExperts):
    pass


class Qwen4ExpTextTopKRouter(Qwen3MoeTopKRouter):
    pass


class Qwen4ExpTextRMSNorm(OffsetRMSNorm):
    def __init__(self, hidden_size, group_size=None, eps=1e-6):
        super().__init__(hidden_size, eps)
        self.group_size = group_size or hidden_size

    def forward(self, x):
        values = x.float().unflatten(-1, (-1, self.group_size))
        values = (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)).flatten(-2)
        return (values * (1 + self.weight.float())).to(x.dtype)


class Qwen4ExpTextRMSNormGated(GatedRMSNorm):
    def __init__(self, hidden_size, eps=1e-6, activation="silu"):
        super().__init__(hidden_size, eps)
        self.activation = activation

    def forward(self, hidden_states, gate):
        if self.activation == "silu":
            return super().forward(hidden_states, gate)
        x = hidden_states.float()
        return (
            x
            * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.variance_epsilon)
            * self.weight
            * gate.float().sigmoid()
        ).to(hidden_states.dtype)


class Qwen4ExpTextGatedDeltaNet(GatedDeltaNet):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.norm = Qwen4ExpTextRMSNormGated(
            self.head_v_dim, config.rms_norm_eps, getattr(config, "output_gate_type", None) or config.hidden_act
        )


class Qwen4ExpTextSparseMoeBlock(HybridMoE):
    mlp_class = Qwen4ExpTextMLP
    experts_class = Qwen4ExpTextExperts
    router_class = Qwen4ExpTextTopKRouter


class Qwen4ExpTextRotaryEmbedding(HybridMultimodalRotaryEmbedding):
    pass


def apply_rotary_pos_emb(q, k=None, cos=None, sin=None, unsqueeze_dim=1):
    cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)

    def rotate(x):
        prefix = x[..., : cos.size(-1)]
        return torch.cat((prefix * cos + rotate_half(prefix) * sin, x[..., cos.size(-1) :]), dim=-1)

    return rotate(q) if k is None else (rotate(q), rotate(k))


class Qwen4ExpTextGatedResidual(nn.Module):
    def __init__(self, config, use_combine=True):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        width = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4ExpTextRMSNorm(width, self.hidden_size, config.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(width, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, width, bias=False)
        self.block_inject_weight = nn.Linear(width, self.hc_count, bias=False) if use_combine else None

    def forward(self, hyper_input):
        x = self.hc_norm(hyper_input)
        residual = self.input_mix_weight_down(x) / self.hc_count
        weights = self.input_mix_weight_up(nn.functional.silu(residual)).sigmoid()
        mixed = (weights * x).unflatten(-1, (self.hc_count, self.hidden_size)).mean(-2)
        if self.block_inject_weight is None:
            return mixed
        gains = 2 * (self.block_inject_weight(x) / self.hc_count).sigmoid()
        return mixed, hyper_input, gains


def _splitmix64(value):
    mask = (1 << 64) - 1
    value &= mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return value ^ (value >> 31)


def _prime_vocabularies(base, count):
    sizes = []
    value = max(2, base)
    while len(sizes) < count:
        if all(value % factor for factor in range(2, math.isqrt(value) + 1)):
            sizes.append(value)
        value += 1
    return sizes


class Qwen4ExpTextNGramEmbedding(nn.Module):
    def __init__(self, config, embedding_dim, layer_idx, ple_layer_index=0):
        super().__init__()
        self.layer_idx = layer_idx
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = self.context_len * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.unigram_vocab_size = config.vocab_size
        self.ngram_vocab_size_base = config.ngram_vocab_size_base
        self.seed = config.seed
        self.eos_token_id = config.eos_token_id
        if isinstance(self.eos_token_id, list):
            self.eos_token_id = self.eos_token_id[0]
        sizes = _prime_vocabularies(self.ngram_vocab_size_base, (ple_layer_index + 1) * self.ngram_heads)
        self.head_vocab_sizes = sizes[-self.ngram_heads :]
        self.head_offsets = [sum(self.head_vocab_sizes[:i]) for i in range(self.ngram_heads)]
        divisor = config.make_ngram_vocab_size_divisible_by
        self.total_vocab_size = math.ceil(sum(self.head_vocab_sizes) / divisor) * divisor
        maximum = torch.iinfo(torch.int64).max // self.unigram_vocab_size // 2
        values = torch.tensor(
            [
                2 * (_splitmix64(self.seed + 10007 * ple_layer_index + (i + 2) * 0x9E3779B97F4A7C15) % maximum) + 1
                for i in range(self.ngram_size)
            ]
        )
        self.register_buffer("layer_multipliers", values)
        self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(self.head_vocab_sizes))
        self.register_buffer("ngram_heads_offsets", torch.tensor(self.head_offsets))
        width = embedding_dim // self.ngram_heads
        bits = getattr(config, "engram_bits", None)
        if bits is None:
            self.ngram_embedding = nn.Embedding(self.total_vocab_size, width)
        else:
            from ....utils.engram import PackedEngramEmbedding

            self.ngram_embedding = PackedEngramEmbedding(self.total_vocab_size, width, bits)

    def _shift_right_ignore_eos(self, token_ids, shift, **kwargs):
        previous = token_ids
        for distance in range(shift):
            shifted = nn.functional.pad(previous, (1, 0), value=self.eos_token_id)[..., :-1]
            if distance:
                shifted = torch.where(previous == self.eos_token_id, self.eos_token_id, shifted)
            previous = shifted
        return previous

    def forward(self, input_ids, cache=None, **kwargs):
        length = input_ids.size(-1)
        if cache is not None:
            if cache.get_conv_state(self.layer_idx, 2) is None and length < self.context_len:
                input_ids = nn.functional.pad(input_ids, (self.context_len - length, 0), value=self.eos_token_id)
            input_ids = cache.update_conv_state(
                input_ids, self.layer_idx, state_idx=2, conv_kernel_size=self.context_len
            )
        hashed = input_ids * self.layer_multipliers[0]
        ids = []
        for offset in range(1, self.ngram_size):
            hashed = hashed ^ (
                self._shift_right_ignore_eos(input_ids, offset, **kwargs) * self.layer_multipliers[offset]
            )
            ids.extend([hashed[..., -length:]] * self.heads_per_ngram)
        buckets = torch.stack(ids, dim=-1) % self.ngram_heads_vocab_sizes + self.ngram_heads_offsets
        return self.ngram_embedding(buckets).flatten(-2)


class Qwen4ExpTextPLELayer(nn.Module):
    def __init__(self, config, layer_idx, ple_layer_index=0):
        super().__init__()
        self.layer_idx = layer_idx
        self.hc_count, self.hidden_size = config.hc_count, config.hidden_size
        size = config.hidden_size * config.hc_count
        self.ple_embedding = Qwen4ExpTextNGramEmbedding(config, config.ple_embed_dim, layer_idx, ple_layer_index)
        self.key_proj = nn.Linear(config.ple_embed_dim, size, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, config.hidden_size, bias=False)
        self.norm_key = Qwen4ExpTextRMSNorm(size, config.hidden_size, config.rms_norm_eps)
        self.norm_query = Qwen4ExpTextRMSNorm(size, config.hidden_size, config.rms_norm_eps)
        self.norm_conv = Qwen4ExpTextRMSNorm(size, config.hidden_size, config.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            size, size, config.ple_conv_kernel_size, dilation=config.ngram_size, groups=size, bias=False
        )
        self.short_conv_state_len = (config.ple_conv_kernel_size - 1) * config.ngram_size

    def forward(self, hidden_states, input_ids, cache=None, conv_mask=None, **kwargs):
        embeddings = self.ple_embedding(input_ids, cache, **kwargs)
        key = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
        query = self.norm_query(hidden_states).reshape_as(key)
        score = (key * query).sum(-1) / math.sqrt(self.hidden_size)
        gain = (score.sign() * score.abs().sqrt()).sigmoid()
        branch = (self.value_proj(embeddings).unsqueeze(-2) * gain.unsqueeze(-1)).flatten(-2)
        if conv_mask is not None:
            branch = branch * conv_mask[:, -branch.size(1) :, None]
        conv = self.norm_conv(branch).transpose(1, 2)
        if conv_mask is not None:
            conv = conv * conv_mask[:, None, -conv.size(-1) :]
        if cache is not None:
            history = cache.get_conv_state(self.layer_idx, 1)
            joined = cache.update_conv_state(
                conv, self.layer_idx, state_idx=1, conv_kernel_size=self.short_conv_state_len
            )
            if history is not None:
                conv = joined
            else:
                conv = nn.functional.pad(conv, (self.short_conv_state_len, 0))
        else:
            conv = nn.functional.pad(conv, (self.short_conv_state_len, 0))
        return branch + nn.functional.silu(self.conv1d(conv)).transpose(1, 2)


class Qwen4ExpPreTrainedModel(HybridPreTrainedModel):
    config_class = Qwen4ExpConfig

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Qwen4ExpTextPLELayer):
            init.zeros_(module.conv1d.weight)


class Qwen4ExpVisionModel(Qwen3_5VisionModel, Qwen4ExpPreTrainedModel):
    config_class = Qwen4ExpVisionConfig


__all__ = [
    "Qwen4ExpConfig",
    "Qwen4ExpPreTrainedModel",
    "Qwen4ExpTextExperts",
    "Qwen4ExpTextGatedDeltaNet",
    "Qwen4ExpTextGatedResidual",
    "Qwen4ExpTextMLP",
    "Qwen4ExpTextNGramEmbedding",
    "Qwen4ExpTextPLELayer",
    "Qwen4ExpTextRMSNorm",
    "Qwen4ExpTextRMSNormGated",
    "Qwen4ExpTextRotaryEmbedding",
    "Qwen4ExpTextSparseMoeBlock",
    "Qwen4ExpTextTopKRouter",
    "Qwen4ExpVisionConfig",
    "Qwen4ExpVisionModel",
    "apply_rotary_pos_emb",
    "eager_attention_forward",
    "load_balancing_loss_func",
]
