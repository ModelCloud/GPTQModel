# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Hybrid latent attention decoder with a per-key gated delta recurrence."""

import torch
from torch import nn
from torch.nn import functional as F

from ...runtime import OutputRecorder
from .._qwen_delta import apply_mask_to_padding_states
from ..deepseek_v3 import modeling_deepseek_v3 as mla
from ..granitemoehybrid.modeling_granitemoehybrid import GraniteMoeHybridModel
from .configuration_bailing_hybrid import BailingHybridConfig


BailingHybridRMSNorm = mla.DeepseekV3RMSNorm
BailingHybridRotaryEmbedding = mla.DeepseekV3RotaryEmbedding
BailingHybridTopkRouter = mla.DeepseekV3TopkRouter


class BailingHybridAttention(mla.DeepseekV3Attention):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.g_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)


class BailingHybridForgetGate(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.linear_num_heads
        self.head_dim = config.linear_head_dim
        width = self.num_heads * self.head_dim
        self.safe_gate = config.kda_safe_gate
        self.lower_bound = config.kda_lower_bound
        self.A_log = nn.Parameter(torch.zeros(self.num_heads))
        self.dt_bias = nn.Parameter(torch.zeros(width))
        self.f_proj = nn.Linear(config.hidden_size, width, bias=False)

    def forward(self, hidden_states):
        signal = (self.f_proj(hidden_states).float() + self.dt_bias).unflatten(-1, (self.num_heads, self.head_dim))
        rates = self.A_log.float().exp().unsqueeze(-1)
        if self.safe_gate:
            return self.lower_bound * torch.sigmoid(rates * signal)
        return -rates * F.softplus(signal)


class BailingHybridRMSNormGated(BailingHybridRMSNorm):
    def forward(self, hidden_states, gate=None):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight.float() * hidden_states
        if gate is not None:
            hidden_states = hidden_states * gate.float().sigmoid()
        return hidden_states.to(input_dtype)


def chunk_kda(q, k, v, log_decay, beta, state):
    length = q.size(1)
    size = 64
    triangle = torch.ones(size, size, dtype=torch.bool, device=q.device)
    diagonal, future = triangle.triu(), triangle.triu(1)
    outputs = []
    for start in range(0, length, size):
        end = min(start + size, length)

        def block(t):
            return F.pad(t[:, start:end].transpose(1, 2).contiguous(), (0, 0, 0, size - end + start))

        qb, kb, vb, g, rate = map(block, (q, k, v, log_decay, beta.unsqueeze(-1)))
        g = g.cumsum(-2)
        decay = (g.unsqueeze(-2) - g.unsqueeze(-3)).masked_fill(future.unsqueeze(-1), -torch.inf).exp()
        scaled = kb * rate
        products = (scaled.unsqueeze(-2) * kb.unsqueeze(-3) * decay).sum(-1)
        inverse = -products.masked_fill(diagonal, 0)
        for row in range(1, end - start):
            base = inverse[..., row, :row].clone()
            inverse[..., row, :row] = base + (base.unsqueeze(-1) * inverse[..., :row, :row].clone()).sum(-2)
        inverse = inverse + torch.eye(size, device=q.device)
        corrected = inverse @ (vb * rate) - (inverse @ (scaled * g.exp())) @ state
        weights = (qb.unsqueeze(-2) * kb.unsqueeze(-3) * decay).sum(-1).masked_fill(future, 0)
        outputs.append(((qb * g.exp()) @ state + weights @ corrected)[:, :, : end - start])
        tail = (g[..., -1:, :] - g).exp()
        state = state * g[..., -1, :].exp().unsqueeze(-1) + (kb * tail).transpose(-1, -2) @ corrected
    return torch.cat(outputs, 2).transpose(1, 2).contiguous(), state


class BailingHybridDeltaAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = config.linear_num_heads
        self.head_dim = config.linear_head_dim
        width = self.num_heads * self.head_dim
        self.conv_kernel_size = config.short_conv_kernel_size
        self.q = nn.Linear(config.hidden_size, width, bias=False)
        self.k = nn.Linear(config.hidden_size, width, bias=False)
        self.v = nn.Linear(config.hidden_size, width, bias=False)
        self.conv1d = nn.Conv1d(
            3 * width,
            3 * width,
            self.conv_kernel_size,
            groups=3 * width,
            padding=self.conv_kernel_size - 1,
            bias=False,
        )
        self.forget_gate = BailingHybridForgetGate(config)
        self.b_proj = nn.Linear(config.hidden_size, self.num_heads, bias=False)
        self.o_norm = BailingHybridRMSNormGated(self.head_dim, config.rms_norm_eps)
        self.out = nn.Linear(width, config.hidden_size, bias=False)
        self.g_proj = nn.Linear(config.hidden_size, width, bias=False)

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        x = apply_mask_to_padding_states(hidden_states, attention_mask)
        qkv = torch.cat((self.q(x), self.k(x), self.v(x)), -1).transpose(1, 2)
        batch, length = x.shape[:2]
        state = None
        if cache is not None:
            if cache.has_previous_state(self.layer_idx):
                state = cache.get_recurrent_state(self.layer_idx)
            qkv = cache.update_conv_state(qkv, self.layer_idx, conv_kernel_size=self.conv_kernel_size)
        mixed = F.silu(self.conv1d(qkv)[..., : qkv.size(-1)])[..., -length:].transpose(1, 2)
        q, k, v = [t.unflatten(-1, (self.num_heads, self.head_dim)).float() for t in mixed.chunk(3, -1)]
        q, k = [t.contiguous() / (t.contiguous().square().sum(-1, keepdim=True) + 1e-6).sqrt() for t in (q, k)]
        q = q * self.head_dim**-0.5
        log_decay = self.forget_gate(x)
        beta = self.b_proj(x).sigmoid()
        if state is None:
            state = q.new_zeros(batch, self.num_heads, self.head_dim, self.head_dim)
        outputs = []
        if length > 1 or cache is None or not cache.has_previous_state(self.layer_idx):
            y, state = chunk_kda(q, k, v, log_decay, beta, state)
        else:
            decay = log_decay.exp()
            for t in range(length):
                key = k[:, t].unsqueeze(-1)
                state = state * decay[:, t].unsqueeze(-1)
                delta = (v[:, t] - (state * key).sum(-2)) * beta[:, t].unsqueeze(-1)
                state = state + key * delta.unsqueeze(-2)
                outputs.append((state * q[:, t].unsqueeze(-1)).sum(-2))
            y = torch.stack(outputs, 1)
        if cache is not None:
            cache.update_recurrent_state(state, self.layer_idx)
        y = y.to(x.dtype)
        return self.out(self.o_norm(y, self.g_proj(x).reshape_as(y)).flatten(-2))


class BailingHybridMLP(mla.DeepseekV3MLP):
    limit = None

    def forward(self, x):
        gate = self.act_fn(self.gate(x))
        up = self.up(x)
        if self.limit:
            gate = gate.clamp(max=self.limit)
            up = up.clamp(-self.limit, self.limit)
        return self.down(gate * up)


class BailingHybridExperts(mla.DeepseekV3Experts):
    limit = None

    def forward(self, hidden_states, top_k_index, top_k_weights):
        if not self.limit:
            return super().forward(hidden_states, top_k_index, top_k_weights)
        output = torch.zeros_like(hidden_states)
        for i in range(self.num_experts):
            slots, tokens = torch.where(top_k_index.T == i)
            gate, up = F.linear(hidden_states[tokens], self.gate_up_proj[i]).chunk(2, -1)
            activated = self.act_fn(gate).clamp(max=self.limit) * up.clamp(-self.limit, self.limit)
            weighted = F.linear(activated, self.down[i]) * top_k_weights[tokens, slots, None]
            output.index_add_(0, tokens, weighted.to(output.dtype))
        return output


class BailingHybridMoE(mla.DeepseekV3MoE):
    experts_class = BailingHybridExperts
    mlp_class = BailingHybridMLP


class BailingHybridDecoderLayer(mla.DeepseekV3DecoderLayer):
    def __init__(self, config, layer_idx):
        nn.Module.__init__(self)
        self.linear = config.layer_types[layer_idx] == "linear_attention"
        self.self_attn = (BailingHybridDeltaAttention if self.linear else BailingHybridAttention)(config, layer_idx)
        self.mlp = (
            BailingHybridMLP(config) if config.mlp_layer_types[layer_idx] == "dense" else BailingHybridMoE(config)
        )
        if isinstance(self.mlp, BailingHybridMoE):
            self.mlp.experts.limit = config.swiglu_limits[layer_idx]
            self.mlp.shared_experts.limit = config.swiglu_limits_shared[layer_idx]
        self.input_layernorm = BailingHybridRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attn_layernorm = BailingHybridRMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, hidden_states, **kwargs):
        update = self.self_attn(self.input_layernorm(hidden_states), **kwargs)
        x = hidden_states + (update if self.linear else update[0])
        return x + self.mlp(self.post_attn_layernorm(x))


class BailingHybridModelBase(mla.DeepseekV3ModelBase):
    _keep_in_fp32_modules_strict = [
        "e_score_correction_bias",
        "router.weight",
        "conv1d",
        "dt_bias",
        "A_log",
    ]

    config_class = BailingHybridConfig

    @classmethod
    def _can_set_attn_implementation(cls):
        return True

    _can_record_outputs = {
        "hidden_states": BailingHybridDecoderLayer,
        "attentions": BailingHybridAttention,
        "router_logits": OutputRecorder(BailingHybridTopkRouter, index=0),
    }


class BailingHybridModel(BailingHybridModelBase, mla.DeepseekV3Model):
    output_class = mla.MoeModelOutputWithPast
    layer_class = BailingHybridDecoderLayer
    # Full-attention and linear-attention layers both track cached tokens;
    # the shared Granite hybrid forward reads this flag from ``self``.
    has_cache_layers = True
    embedding_multiplier = 1.0
    forward = GraniteMoeHybridModel.forward


class BailingHybridForCausalLM(BailingHybridModelBase, mla.DeepseekV3ForCausalLM):
    decoder_class = BailingHybridModel
