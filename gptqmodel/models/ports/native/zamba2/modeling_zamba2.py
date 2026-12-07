# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Zamba2 decoder with grouped state-space scans and shared attention adapters."""

import torch
from torch import nn
from torch.nn import functional as F
from gptqmodel_torch.activations import ACT2FN
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from ...dbrx_ops import apply_rotary_pos_emb, eager_attention_forward, repeat_kv, rotate_half
from ..jamba.modeling_jamba import apply_mask_to_padding_states, causal_conv1d_forward
from ..mistral import modeling_mistral as mistral
from ..zamba import modeling_zamba as zamba
from .configuration_zamba2 import Zamba2Config


class Zamba2RMSNorm(mistral.MistralRMSNorm):
    pass


class Zamba2RMSNormGated(Zamba2RMSNorm):
    def __init__(self, hidden_size, group_size, eps=1e-6):
        super().__init__(hidden_size, eps)
        self.group_size = group_size

    def forward(self, hidden_states, gate=None):
        x = hidden_states.float()
        if gate is not None:
            x = x * F.silu(gate.float())
        grouped = x.unflatten(-1, (-1, self.group_size))
        normalized = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + self.variance_epsilon)
        return (self.weight * normalized.flatten(-2)).to(hidden_states.dtype)


def segment_sum(x):
    length = x.size(-1)
    tiled = x.unsqueeze(-1).expand(*x.shape, length)
    triangle = torch.ones((length, length), dtype=torch.bool, device=x.device)
    sums = tiled.masked_fill(~triangle.tril(-1), 0).cumsum(-2)
    return sums.masked_fill(~triangle.tril(), -torch.inf)


def chunk_scan(x, dt, a, b, c, direct, chunk_size, previous=None):
    batch, length, heads, dim = x.shape
    pad = -length % chunk_size

    def chunks(value):
        if pad:
            zeros = value.new_zeros(batch, pad, *value.shape[2:])
            value = torch.cat((value, zeros), dim=1)
        return value.unflatten(1, (-1, chunk_size))

    scaled = chunks(x * dt.unsqueeze(-1))
    rates = chunks(dt * a).permute(0, 3, 1, 2)
    totals = rates.cumsum(-1)
    b, c = chunks(b), chunks(c)
    mixing = torch.einsum("bcthn,bcshn->bctsh", c, b)
    mixing = mixing * segment_sum(rates).exp().permute(0, 2, 3, 4, 1)
    within = torch.einsum("bctsh,bcshp->bcthp", mixing, scaled)
    rest = (totals[..., -1:] - totals).exp().permute(0, 2, 3, 1)
    entering = torch.einsum("bcthp,bcthn->bchpn", scaled, b * rest.unsqueeze(-1))
    carry = torch.zeros_like(entering[:, 0]) if previous is None else previous
    cross = []
    for i in range(entering.shape[1]):
        cross.append(carry)
        carry = carry * totals[:, :, i, -1].exp()[:, :, None, None] + entering[:, i]
    cross = torch.stack(cross, 1)
    propagated = torch.einsum("bcthn,bchpn->bcthp", c, cross) * totals.exp().permute(0, 2, 3, 1).unsqueeze(-1)
    return (within + propagated).flatten(1, 2)[:, :length] + x * direct[:, None], carry


class Zamba2MambaMixer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.n_mamba_heads
        self.ssm_state_size = config.mamba_d_state
        self.intermediate_size = inner = getattr(config, "mamba_inner_size", config.mamba_expand * config.hidden_size)
        self.conv_kernel_size = config.mamba_d_conv
        self.n_groups = config.mamba_ngroups
        self.head_dim = config.mamba_headdim
        self.chunk_size = config.chunk_size
        self.time_step_limit = (config.time_step_min, float("inf"))
        self.activation = getattr(config, "hidden_mamba_act", "silu")
        self.conv_dim = inner + 2 * self.n_groups * self.ssm_state_size
        self.dt_bias = nn.Parameter(torch.zeros(self.num_heads))
        self.A_log = nn.Parameter(torch.arange(1, self.num_heads + 1, dtype=torch.get_default_dtype()).log())
        self.D = nn.Parameter(torch.ones(self.num_heads))
        self.act = ACT2FN[self.activation]
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            self.conv_kernel_size,
            groups=self.conv_dim,
            padding=self.conv_kernel_size - 1,
            bias=config.use_conv_bias,
        )
        self.in_proj = nn.Linear(
            config.hidden_size, inner + self.conv_dim + self.num_heads, bias=config.add_bias_linear
        )
        self.norm = Zamba2RMSNormGated(inner, inner // self.n_groups, eps=1e-5)
        self.out_proj = nn.Linear(inner, config.hidden_size, bias=config.add_bias_linear)

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        inputs = apply_mask_to_padding_states(hidden_states, attention_mask)
        gate, conv, dt = self.in_proj(inputs).split([self.intermediate_size, self.conv_dim, self.num_heads], -1)
        previous = cache.get_recurrent_state(self.layer_idx) if cache is not None else None
        conv = causal_conv1d_forward(self.conv1d, conv.transpose(1, 2), cache, self.layer_idx, self.activation)
        conv = apply_mask_to_padding_states(conv.transpose(1, 2), attention_mask)
        x, b, c = conv.split([self.intermediate_size] + [self.n_groups * self.ssm_state_size] * 2, -1)
        x = x.reshape(batch, length, self.num_heads, self.head_dim).float()
        b, c = (
            v.reshape(batch, length, self.n_groups, -1).repeat_interleave(self.num_heads // self.n_groups, 2).float()
            for v in (b, c)
        )
        dt = F.softplus(dt.float() + self.dt_bias.float()).clamp(*self.time_step_limit)
        a = -self.A_log.float().exp()
        if previous is not None and length == 1:
            decay = (dt[:, 0] * a).exp()
            drive = dt[:, 0, :, None, None] * b[:, 0, :, None, :] * x[:, 0, :, :, None]
            state = previous * decay[:, :, None, None] + drive
            y = (state * c[:, 0, :, None, :]).sum(-1).unsqueeze(1) + x * self.D[:, None]
        else:
            y, state = chunk_scan(x, dt, a, b, c, self.D, self.chunk_size, previous)
        if cache is not None:
            cache.update_recurrent_state(state, self.layer_idx)
        return self.out_proj(self.norm(y.flatten(-2).to(hidden_states.dtype), gate))


class Zamba2RotaryEmbedding(mistral.MistralRotaryEmbedding):
    pass


def adapters(count, in_size, out_size, rank):
    return nn.ModuleList(
        nn.Sequential(nn.Linear(in_size, rank, bias=False), nn.Linear(rank, out_size, bias=False))
        for _ in range(count)
    )


class Zamba2Attention(zamba.ZambaAttention):
    def __init__(self, config, block_id=0):
        super().__init__(config)
        self.layer_dic = {idx: n for n, idx in enumerate(config.hybrid_layer_ids[block_id :: config.num_mem_blocks])}
        if config.use_shared_attention_adapter:
            for name in ("q", "k", "v"):
                proj = getattr(self, f"{name}_proj")
                setattr(
                    self,
                    f"linear_{name}_adapter_list",
                    adapters(len(self.layer_dic), proj.in_features, proj.out_features, config.adapter_rank),
                )

    def forward(self, hidden_states, layer_idx, attention_mask=None, cache=None, position_embeddings=None, **kwargs):
        if not hasattr(self, "linear_q_adapter_list"):
            return super().forward(hidden_states, layer_idx, attention_mask, cache, position_embeddings, **kwargs)
        batch, length = hidden_states.shape[:2]
        projected = []
        for name in ("q", "k", "v"):
            base = getattr(self, f"{name}_proj")(hidden_states)
            adapter = getattr(self, f"linear_{name}_adapter_list")[self.layer_dic[layer_idx]]
            projected.append((base + adapter(hidden_states)).reshape(batch, length, -1, self.head_dim).transpose(1, 2))
        q, k, v = projected
        if position_embeddings is not None:
            q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if cache is not None:
            k, v = cache.update(k, v, layer_idx)
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        y, weights = attend(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.scaling,
            dropout=self.config.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.o_proj(y.reshape(batch, length, -1)), weights


class Zamba2MLP(nn.Module):
    def __init__(self, config, num_fwd_mem_blocks=None, block_id=0):
        super().__init__()
        self.layer_dic = {idx: n for n, idx in enumerate(config.hybrid_layer_ids[block_id :: config.num_mem_blocks])}
        self.gate_up_proj = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]
        self.gate_up_proj_adapter_list = adapters(
            num_fwd_mem_blocks or len(self.layer_dic),
            config.hidden_size,
            2 * config.intermediate_size,
            config.adapter_rank,
        )

    def forward(self, hidden_state, layer_idx=None):
        gate, value = (
            self.gate_up_proj(hidden_state) + self.gate_up_proj_adapter_list[self.layer_dic[layer_idx]](hidden_state)
        ).chunk(2, dim=-1)
        return self.down_proj(self.act_fn(gate) * value)


class Zamba2AttentionDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, block_id=0, layer_idx=None):
        super().__init__()
        self.self_attn = Zamba2Attention(config, block_id)
        self.feed_forward = Zamba2MLP(config, block_id=block_id)
        self.input_layernorm = Zamba2RMSNorm(config.attention_hidden_size, config.rms_norm_eps)
        self.pre_ff_layernorm = Zamba2RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, original_hidden_states, layer_idx, attention_mask=None, cache=None, **kwargs):
        inputs = torch.cat((hidden_states, original_hidden_states), -1)
        x, _ = self.self_attn(self.input_layernorm(inputs), layer_idx, attention_mask, cache, **kwargs)
        return self.feed_forward(self.pre_ff_layernorm(x), layer_idx)


class Zamba2MambaDecoderLayer(zamba.ZambaMambaDecoderLayer):
    mixer_class = Zamba2MambaMixer
    norm_class = Zamba2RMSNorm


class Zamba2HybridLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.linear = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.mamba_decoder = Zamba2MambaDecoderLayer(config, layer_idx)
        block_id = config.hybrid_layer_ids.index(layer_idx) % config.num_mem_blocks
        self.shared_transformer = Zamba2AttentionDecoderLayer(config, block_id)

    def forward(
        self,
        hidden_states,
        original_hidden_states,
        layer_idx,
        attention_mask=None,
        causal_mask=None,
        cache=None,
        **kwargs,
    ):
        extra = self.shared_transformer(hidden_states, original_hidden_states, layer_idx, causal_mask, cache, **kwargs)
        return self.mamba_decoder(
            hidden_states, attention_mask=attention_mask, cache=cache, transformer_hidden_states=self.linear(extra)
        )


class Zamba2PreTrainedModel(zamba.ZambaPreTrainedModel):
    config_class = Zamba2Config
    _no_split_modules = ["Zamba2MambaDecoderLayer", "Zamba2HybridLayer"]
    _can_record_outputs = {"hidden_states": Zamba2MambaDecoderLayer, "attentions": Zamba2Attention}


class Zamba2Model(Zamba2PreTrainedModel, zamba.ZambaModel):
    recurrent_class = Zamba2MambaDecoderLayer
    hybrid_class = Zamba2HybridLayer
    norm_class = Zamba2RMSNorm
    rotary_class = Zamba2RotaryEmbedding
    shared_name = "shared_transformer"


class Zamba2ForCausalLM(Zamba2PreTrainedModel, zamba.ZambaForCausalLM):
    decoder_class = Zamba2Model


class Zamba2ForSequenceClassification(Zamba2PreTrainedModel, zamba.ZambaForSequenceClassification):
    decoder_class = Zamba2Model
