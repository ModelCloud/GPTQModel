# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Raon1-Mini residual streams, attention and expert layers shared by both runtimes."""

from __future__ import annotations

import math
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .mixtral import select_expert_scores
from .nn import inverse_rms, rms_norm


# ---------------------------------------------------------------------------------------------
# primitives
# ---------------------------------------------------------------------------------------------
class Raon1MiniRMSNorm(nn.Module):
    """RMSNorm with fp32 statistics, plain (non zero-centered) gamma, no bias."""

    def __init__(self, dim: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, hidden: torch.Tensor, *, keep_fp32: bool = False) -> torch.Tensor:
        normed = rms_norm(hidden.float(), self.eps) * self.weight.float()
        return normed if keep_fp32 else normed.to(hidden.dtype)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.eps}"


def situ_glu(gate: torch.Tensor, value: torch.Tensor, gate_beta: float, value_beta: float) -> torch.Tensor:
    """SiTU-GLU in fp32: ``gate_beta*tanh(g/gate_beta)*sigmoid(g) * value_beta*tanh(v/value_beta)``."""
    g = gate.float()
    v = value.float()
    return (gate_beta * torch.tanh(g / gate_beta) * torch.sigmoid(g)) * (value_beta * torch.tanh(v / value_beta))


def helmert_basis(n: int) -> torch.Tensor:
    """Orthonormal ``Q`` in ``R^{n x (n-1)}`` with ``Q^T Q = I`` and ``Q^T 1 = 0``."""
    q = torch.zeros(n, n - 1, dtype=torch.float32)
    for k in range(1, n):
        q[:k, k - 1] = 1.0
        q[k, k - 1] = -float(k)
        q[:, k - 1] /= math.sqrt(k * (k + 1.0))
    return q


def _raon_mhc_constants(n: int, device: torch.device):
    eye = torch.eye(n, dtype=torch.float32, device=device)
    return helmert_basis(n).to(device), eye, 0.5 * (eye + torch.full_like(eye, 1.0 / n))


# ---------------------------------------------------------------------------------------------
# Raon_mHC multi-stream residual
# ---------------------------------------------------------------------------------------------
class RaonMHCStreamMix(nn.Module):
    """The ``res.*`` parameters of one Raon_mHC site: the stream-to-stream residual chart."""

    def __init__(self, num_streams: int, hidden_size: int) -> None:
        super().__init__()
        m = (num_streams - 1) ** 2
        self.phi_z = nn.Parameter(torch.zeros(m, num_streams * hidden_size))
        self.alpha_z = nn.Parameter(torch.ones(()))
        self.b_z = nn.Parameter(torch.zeros(m))
        self.eta = nn.Parameter(torch.zeros((), dtype=torch.float32))

    def forward(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.phi_z, self.alpha_z, self.b_z, self.eta


class RaonMHC(nn.Module):
    """One Raon_mHC site (attention or MLP): selects the branch input from the streams and writes back.

    ``route`` returns fp32 coefficients ``h_pre [N, n]``, ``h_post [N, n]`` and ``h_res [N, n, n]``
    for ``N = batch*seq`` rows (Raon_mHC chart:
    ``E = Q Z Q^T``, ``rho = max(0, max(-E/B))``, ``Phi = B + E/(1+rho)``, ``H = (1-gamma) I + gamma Phi``
    with ``B = (I + 11^T/n)/2`` and ``gamma = sigmoid(eta)``).
    """

    def __init__(self, config) -> None:
        super().__init__()
        n, c = config.raon_mhc_streams, config.hidden_size
        self.num_streams = n
        self.eps = config.raon_mhc_selector_eps
        self.post_factor = config.raon_mhc_post_factor
        self.phi_pre = nn.Parameter(torch.zeros(n, n * c))
        self.phi_post = nn.Parameter(torch.zeros(n, n * c))
        self.alpha_pre = nn.Parameter(torch.ones(()))
        self.alpha_post = nn.Parameter(torch.ones(()))
        self.b_pre = nn.Parameter(torch.zeros(n))
        self.b_post = nn.Parameter(torch.zeros(n))
        self.res = RaonMHCStreamMix(n, c)

    def route(self, stream: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self(stream)

    def forward(self, stream: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        phi_z, alpha_z, b_z, eta = self.res()
        n = self.num_streams
        rows = stream.shape[0] * stream.shape[1]
        flat = stream.reshape(rows, n * stream.shape[-1])
        weight = torch.cat([self.phi_pre, self.phi_post, phi_z], dim=0)
        # RMS scale applied AFTER the (model-dtype) selector GEMM, as in training.
        inv = inverse_rms(flat.float(), self.eps)
        z = F.linear(flat, weight.to(flat.dtype)).float() * inv
        t_pre = self.alpha_pre.float() * z[:, :n] + self.b_pre.float()
        t_post = self.alpha_post.float() * z[:, n : 2 * n] + self.b_post.float()
        t_z = alpha_z.float() * z[:, 2 * n :] + b_z.float()
        h_pre = torch.sigmoid(t_pre)
        h_post = self.post_factor * torch.sigmoid(t_post)
        nm = n - 1
        helmert, eye, chart_b = _raon_mhc_constants(n, z.device)
        e = torch.einsum("im,bmk,jk->bij", helmert, t_z.reshape(rows, nm, nm), helmert)
        rho = (-e / chart_b).amax(dim=(-2, -1)).clamp_min(0.0)
        phi = chart_b + e / (1.0 + rho)[:, None, None]
        gamma = torch.sigmoid(eta.float())
        h_res = (1.0 - gamma) * eye + gamma * phi
        return h_pre, h_post, h_res

    @staticmethod
    def aggregate(stream_f32: torch.Tensor, h_pre: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """``[N, n, C]`` fp32 streams -> ``[N, C]`` branch input in the model dtype."""
        return torch.einsum("bn,bnc->bc", h_pre, stream_f32).to(dtype)

    @staticmethod
    def mix(
        stream_f32: torch.Tensor,
        branch_out: torch.Tensor,
        h_post: torch.Tensor,
        h_res: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Residual mixing plus the branch write-back, rounded once to the model dtype."""
        mixed = torch.einsum("bij,bjc->bic", h_res, stream_f32)
        return (mixed + h_post.unsqueeze(-1) * branch_out.float().unsqueeze(1)).to(dtype)


# ---------------------------------------------------------------------------------------------
# RDA (Raon Delta Attention)
# ---------------------------------------------------------------------------------------------
class Raon1MiniShortConv(nn.Module):
    """Depthwise causal conv (no bias) whose weight is stored squeezed as ``[channels, kernel]``."""

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(channels, kernel_size))
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor, state: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """``x [B, T, C]`` raw rows -> silu(conv) ``[B, T, C]`` in x's dtype, plus the new raw window ``[B, C, K-1]``."""
        channels = x.shape[-1]
        k = self.kernel_size
        signal = x.transpose(1, 2)  # [B, C, T]
        padded = F.pad(signal, (k - 1, 0)) if state is None else torch.cat([state.to(signal.dtype), signal], dim=-1)
        # fp32 accumulation and silu, one rounding on the output (causal_conv1d semantics).
        out = F.conv1d(padded.float(), self.weight.float().unsqueeze(1), groups=channels)
        new_state = padded[..., -(k - 1) :] if k > 1 else padded[..., :0]
        return F.silu(out).to(x.dtype).transpose(1, 2), new_state


def torch_recurrent_rda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """V-first delta rule, token serial, fp32 state ``[B, H, V, K]``. Reference for the fused kernels.

    ``q/k/v [B, T, H, D]`` (q already l2-normalised and scaled, k l2-normalised), ``log_alpha [B, T, H, K]``
    fp32 log decay, ``beta [B, T, H]``. Returns ``out [B, T, H, V]`` in v's dtype and the final state.
    """
    batch, seq, heads, key_dim = k.shape
    value_dim = v.shape[-1]
    if state is None:
        state = torch.zeros(batch, heads, value_dim, key_dim, dtype=torch.float32, device=q.device)
    else:
        state = state.float()
    out = torch.empty(batch, seq, heads, value_dim, dtype=torch.float32, device=q.device)
    qf, kf, vf, bf = q.float(), k.float(), v.float(), beta.float()
    for t in range(seq):
        state = state * torch.exp(log_alpha[:, t]).unsqueeze(-2)
        predicted = torch.einsum("bhvk,bhk->bhv", state, kf[:, t])
        error = vf[:, t] - predicted
        state = state + bf[:, t][..., None, None] * torch.einsum("bhv,bhk->bhvk", error, kf[:, t])
        out[:, t] = torch.einsum("bhvk,bhk->bhv", state, qf[:, t])
    return out.to(v.dtype), state


class Raon1MiniRDA(nn.Module):
    """Raon Delta Attention layer: gated delta-rule linear attention with short convolutions and a write gate."""

    def __init__(self, config, *, linear=nn.Linear) -> None:
        super().__init__()
        hidden = config.hidden_size
        recurrent = config.recurrent_attention
        self.num_heads = recurrent.heads
        self.head_dim = recurrent.head_dim
        self.proj_size = self.num_heads * self.head_dim
        self.gate_lower_bound = recurrent.gate_lower_bound
        self.norm_eps = config.rms_norm_eps
        kernel = recurrent.conv_kernel_size
        self.q_proj = linear(hidden, self.proj_size, bias=False)
        self.k_proj = linear(hidden, self.proj_size, bias=False)
        self.v_proj = linear(hidden, self.proj_size, bias=False)
        self.q_conv1d = Raon1MiniShortConv(self.proj_size, kernel)
        self.k_conv1d = Raon1MiniShortConv(self.proj_size, kernel)
        self.v_conv1d = Raon1MiniShortConv(self.proj_size, kernel)
        self.f_a_proj = linear(hidden, recurrent.decay_rank, bias=False)
        self.f_b_proj = linear(recurrent.decay_rank, self.proj_size, bias=False)
        self.b_proj = linear(hidden, self.num_heads, bias=False)
        self.rda_w_proj = linear(hidden, self.num_heads, bias=False)
        self.g_proj = linear(hidden, self.proj_size, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.zeros(self.proj_size, dtype=torch.float32))
        self.o_norm = Raon1MiniRMSNorm(self.head_dim, config.rms_norm_eps)
        self.o_proj = linear(self.proj_size, hidden, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        cache,
        layer_idx: int,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch, seq, _ = hidden.shape
        dtype = hidden.dtype
        if token_mask is not None:
            hidden = hidden * token_mask[..., None].to(dtype)
        q = self.q_proj(hidden)
        k = self.k_proj(hidden)
        v = self.v_proj(hidden)
        gate = self.g_proj(hidden)
        beta_raw = self.b_proj(hidden)
        rda_delta = self.rda_w_proj(hidden)
        decay_raw = self.f_b_proj(self.f_a_proj(hidden))

        conv_state = recurrent_state = None
        if cache is not None:
            conv_state = cache.get_conv_state(layer_idx)
            recurrent_state = cache.get_recurrent_state(layer_idx)
        q_hist = k_hist = v_hist = None
        if conv_state is not None:
            q_hist, k_hist, v_hist = conv_state.split(self.proj_size, dim=1)
        q, q_hist = self.q_conv1d(q, q_hist)
        k, k_hist = self.k_conv1d(k, k_hist)
        v, v_hist = self.v_conv1d(v, v_hist)
        if cache is not None:
            history = torch.cat([q_hist, k_hist, v_hist], dim=1)
            self.store_history(cache, layer_idx, history, seq)

        q = q.reshape(batch, seq, self.num_heads, self.head_dim)
        k = k.reshape(batch, seq, self.num_heads, self.head_dim)
        v = v.reshape(batch, seq, self.num_heads, self.head_dim)
        # _prepare_after_conv: l2-normalise q/k in fp32 (eps 1e-6), scale q by key_dim**-0.5.
        q = F.normalize(q.float(), dim=-1, eps=1e-6).to(dtype) * (self.head_dim**-0.5)
        k = F.normalize(k.float(), dim=-1, eps=1e-6).to(dtype)
        # Log decay (per-head scale, lower bound): fp32.
        decay = decay_raw.float().reshape(batch, seq, self.num_heads, self.head_dim) + self.dt_bias.float().reshape(
            self.num_heads, self.head_dim
        )
        scaled = torch.exp(self.A_log.float())[None, None, :, None] * decay
        log_alpha = (
            -F.softplus(scaled) if self.gate_lower_bound is None else self.gate_lower_bound * torch.sigmoid(scaled)
        )
        beta = torch.sigmoid(beta_raw.float()).to(dtype)
        # RDA: write gate sigmoid(beta+delta), erase gate sigmoid(beta); realised as a fp32 value scale.
        ratio = torch.exp(F.logsigmoid(beta_raw.float() + rda_delta.float()) - F.logsigmoid(beta_raw.float()))
        v = (v.float() * ratio.unsqueeze(-1)).to(dtype)

        out, final_state = self._core(q, k, v, log_alpha.contiguous(), beta, recurrent_state)
        if cache is not None:
            cache.update_recurrent_state(final_state, layer_idx)
        # Per-head RMSNorm then sigmoid output gate, both in fp32, one rounding.
        normed = self.o_norm(out.reshape(-1, self.head_dim), keep_fp32=True)
        gated = (normed * torch.sigmoid(gate.float().reshape(-1, self.head_dim))).to(dtype)
        return self.o_proj(gated.reshape(batch, seq, self.proj_size))

    @staticmethod
    def store_history(cache, layer_idx, history, seq):
        if history.size(-1):
            cache.update_conv_state(history, layer_idx, conv_kernel_size=history.size(-1))

    def _core(self, q, k, v, log_alpha, beta, state):
        return torch_recurrent_rda(q, k, v, log_alpha, beta, state)


# ---------------------------------------------------------------------------------------------
# NoPE gated MLA
# ---------------------------------------------------------------------------------------------
class Raon1MiniMLA(nn.Module):
    """Multi-head latent attention without positional encoding and with a sigmoid output gate.

    The 64 "rope" channels are never rotated: they are extra key/query channels shared across heads
    (``k_pe`` is expanded over heads), so scores are 192-wide dot products scaled by ``1/sqrt(192)``.
    """

    def __init__(self, config, *, linear=nn.Linear) -> None:
        super().__init__()
        hidden = config.hidden_size
        self.num_heads = config.attention_heads
        self.qk_nope = config.qk_nope_head_dim
        self.qk_pe = config.qk_rope_head_dim
        self.v_dim = config.v_head_dim
        self.config = config
        self.q_head_dim = self.qk_nope + self.qk_pe
        self.kv_lora_rank = config.kv_lora_rank
        self.softmax_scale = self.q_head_dim**-0.5
        self.use_output_gate = config.mla_use_output_gate
        self.q_a_proj = linear(hidden, config.q_lora_rank, bias=False)
        self.q_a_layernorm = Raon1MiniRMSNorm(config.q_lora_rank, config.mla_latent_norm_eps)
        self.q_b_proj = linear(config.q_lora_rank, self.num_heads * self.q_head_dim, bias=False)
        self.kv_a_proj_with_mqa = linear(hidden, config.kv_lora_rank + self.qk_pe, bias=False)
        self.kv_a_layernorm = Raon1MiniRMSNorm(config.kv_lora_rank, config.mla_latent_norm_eps)
        self.kv_b_proj = linear(
            config.kv_lora_rank,
            self.num_heads * (self.qk_nope + self.v_dim),
            bias=False,
        )
        if self.use_output_gate:
            self.g_proj = linear(hidden, self.num_heads * self.v_dim, bias=False)
        self.o_proj = linear(self.num_heads * self.v_dim, hidden, bias=False)

    def forward(
        self,
        hidden: torch.Tensor,
        cache,
        layer_idx: int,
        attention_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        batch, seq, _ = hidden.shape
        dtype = hidden.dtype
        q_lat = self.q_a_layernorm(self.q_a_proj(hidden))
        q = self.q_b_proj(q_lat).reshape(batch, seq, self.num_heads, self.q_head_dim)
        kv_full = self.kv_a_proj_with_mqa(hidden)
        kv_lat, k_pe = torch.split(kv_full, [self.kv_lora_rank, self.qk_pe], dim=-1)
        kv = self.kv_b_proj(self.kv_a_layernorm(kv_lat)).reshape(batch, seq, self.num_heads, self.qk_nope + self.v_dim)
        k_nope, value = torch.split(kv, [self.qk_nope, self.v_dim], dim=-1)
        key = torch.cat(
            [k_nope, k_pe.unsqueeze(2).expand(batch, seq, self.num_heads, self.qk_pe)],
            dim=-1,
        )

        query = q.transpose(1, 2)  # [B, H, T, 192]
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        if cache is not None:
            key, value = cache.update(key, value, layer_idx)
        kv_len = key.shape[2]
        if attention_mask is None and seq > 1 and kv_len != seq:
            # Chunked prefill after cached tokens: explicit causal mask with the cache offset.
            offset = kv_len - seq
            attention_mask = torch.ones(seq, kv_len, dtype=torch.bool, device=hidden.device).tril(offset)[None, None]
        if self.config._attn_implementation == "eager":
            scores = query.float() @ key.float().transpose(-1, -2) * self.softmax_scale
            if attention_mask is None and seq > 1:
                attention_mask = torch.ones(seq, kv_len, dtype=torch.bool, device=hidden.device).tril(kv_len - seq)
            if attention_mask is not None:
                if attention_mask.dtype == torch.bool:
                    scores = scores.masked_fill(~attention_mask, float("-inf"))
                else:
                    scores = scores + attention_mask
            context = torch.nan_to_num(scores.softmax(-1)).to(dtype) @ value
        else:
            context = F.scaled_dot_product_attention(
                query,
                key,
                value,
                attn_mask=attention_mask,
                is_causal=attention_mask is None and seq > 1,
                scale=self.softmax_scale,
            )
        context = context.transpose(1, 2).reshape(batch, seq, self.num_heads * self.v_dim)
        if self.use_output_gate:
            # The training NoPE path evaluates the gate in the activation dtype.
            context = context * torch.sigmoid(self.g_proj(hidden))
        return self.o_proj(context.to(dtype))


# ---------------------------------------------------------------------------------------------
# MLPs
# ---------------------------------------------------------------------------------------------
class Raon1MiniMLP(nn.Module):
    """SiTU-GLU MLP: ``down(situ_glu(gate(x), up(x)))``. Used for the dense layer and the shared expert."""

    def __init__(self, config, intermediate_size: int, *, linear=nn.Linear) -> None:
        super().__init__()
        self.gate_proj = linear(config.hidden_size, intermediate_size, bias=False)
        self.up_proj = linear(config.hidden_size, intermediate_size, bias=False)
        self.down_proj = linear(intermediate_size, config.hidden_size, bias=False)
        self.gate_beta = config.activation_situ_beta
        self.value_beta = config.activation_situ_linear_beta

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        act = situ_glu(
            self.gate_proj(hidden),
            self.up_proj(hidden),
            self.gate_beta,
            self.value_beta,
        )
        return self.down_proj(act.to(hidden.dtype))


class Raon1MiniRouter(nn.Module):
    """Sigmoid router with the aux-loss-free expert bias (``e_score_correction_bias``) used for selection only."""

    def __init__(self, config) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(config.experts, config.hidden_size))
        self.e_score_correction_bias = nn.Parameter(torch.zeros(config.experts, dtype=torch.float32))
        self.top_k = config.experts_per_token
        self.renormalize = config.moe_renormalize
        self.scaling = config.routed_scaling_factor
        if config.moe_router_activation_func != "sigmoid":
            raise NotImplementedError("raon-1-mini uses the sigmoid router.")

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``[N, C]`` -> (top-k expert indices ``[N, k]``, fp32 routing weights ``[N, k]``)."""
        logits = F.linear(hidden.float(), self.weight.float())
        scores = torch.sigmoid(logits)
        chosen, top = select_expert_scores(scores, self.e_score_correction_bias.float(), self.top_k, normalize=False)
        if self.renormalize:
            chosen = chosen / (chosen.sum(-1, keepdim=True) + 1e-20)
        return top, chosen * self.scaling


class Raon1MiniMoE(nn.Module):
    """Routed experts plus the always-on shared expert.

    Each used MXFP8 expert is expanded to the activation dtype for its current
    projection only. No packed-stack rebinding or persistent dense cache is used.
    """

    def __init__(self, config, *, linear=nn.Linear, expert=None) -> None:
        super().__init__()
        self.num_experts = config.experts
        self.top_k = config.experts_per_token
        self.intermediate_size = config.moe_intermediate_size
        self.gate_beta = config.activation_situ_beta
        self.value_beta = config.activation_situ_linear_beta
        self.gate = Raon1MiniRouter(config)
        if expert is None:
            expert = partial(Raon1MiniMLP, intermediate_size=config.moe_intermediate_size, linear=linear)
        self.experts = nn.ModuleList(expert(config) for _ in range(config.experts))
        shared_size = config.moe_intermediate_size * config.shared_experts
        self.shared_experts = Raon1MiniMLP(config, shared_size, linear=linear) if shared_size else None

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        batch, seq, dim = hidden.shape
        flat = hidden.reshape(-1, dim)
        top, probs = self.gate(flat)
        out = torch.zeros_like(flat, dtype=torch.float32)
        hits = torch.bincount(top.flatten(), minlength=self.num_experts)
        for expert_index in hits.nonzero().flatten().tolist():
            rows, slots = torch.where(top == expert_index)
            values = self.experts[expert_index](flat.index_select(0, rows))
            out.index_add_(0, rows, values.float() * probs[rows, slots, None])
        out = out.to(hidden.dtype)
        if self.shared_experts is not None:
            out = out + self.shared_experts(flat)
        return out.reshape(batch, seq, dim)


def register_steering(layer, width):
    layer.moe.register_buffer("reasoning_effort_steering", torch.zeros(width, dtype=torch.float32))


class Raon1MiniLayer(nn.Module):
    """One Raon_mHC-wired layer: attention site then MLP site, each with its own selector."""

    def __init__(self, config, layer_idx: int, *, linear=nn.Linear, rda=Raon1MiniRDA, moe=Raon1MiniMoE) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_rda = config.is_rda_layer(layer_idx)
        self.is_moe = config.is_moe_layer(layer_idx)
        self.layer_type = "linear_attention" if self.is_rda else "full_attention"
        self.input_layernorm = Raon1MiniRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = Raon1MiniRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.self_attn = (rda if self.is_rda else Raon1MiniMLA)(config, linear=linear)
        self.self_attn_raon_mhc = RaonMHC(config)
        self.mlp_raon_mhc = RaonMHC(config)
        if self.is_moe:
            self.moe = moe(config, linear=linear)
        else:
            self.mlp = Raon1MiniMLP(config, config.intermediate_size, linear=linear)

    def forward(
        self,
        stream: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None,
        token_mask: torch.Tensor | None,
        cache,
        effort_alpha=0.0,
    ) -> torch.Tensor:
        batch, seq, n, dim = stream.shape
        dtype = stream.dtype
        rows = stream.reshape(batch * seq, n, dim)

        h_pre, h_post, h_res = self.self_attn_raon_mhc.route(stream)
        sf = rows.float()
        branch_in = self.input_layernorm(RaonMHC.aggregate(sf, h_pre, dtype)).reshape(batch, seq, dim)
        if self.is_rda:
            branch_out = self.self_attn(branch_in, cache, self.layer_idx, token_mask)
        else:
            branch_out = self.self_attn(branch_in, cache, self.layer_idx, attention_mask)
        rows = RaonMHC.mix(sf, branch_out.reshape(batch * seq, dim), h_post, h_res, dtype)

        h_pre, h_post, h_res = self.mlp_raon_mhc.route(rows.reshape(batch, seq, n, dim))
        sf = rows.float()
        branch_in = self.post_attention_layernorm(RaonMHC.aggregate(sf, h_pre, dtype)).reshape(batch, seq, dim)
        branch_out = self.moe(branch_in) if self.is_moe else self.mlp(branch_in)
        if effort_alpha and hasattr(getattr(self, "moe", None), "reasoning_effort_steering"):
            branch_out = (branch_out.float() + effort_alpha * self.moe.reasoning_effort_steering).to(dtype)
        rows = RaonMHC.mix(sf, branch_out.reshape(batch * seq, dim), h_post, h_res, dtype)
        return rows.reshape(batch, seq, n, dim)


class Raon1MiniStreamReadout(nn.Module):
    """Parameter-free reduction of the Raon_mHC streams ``[B, T, n, D]`` to ``[B, T, D]`` (fp32 mean).

    The model output is ``norm(readout(final streams))``; ``hidden_states`` records every readout call, i.e. the
    reduced streams entering each layer, with the last entry tied to the final-normalized output.
    """

    def forward(self, stream: torch.Tensor) -> torch.Tensor:
        return stream.float().mean(2).to(stream.dtype)
