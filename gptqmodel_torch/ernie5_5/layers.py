# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed projections, hyper-connections and attention for ERNIE 5.5."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .cache import HCARowState, MLARowState
from .ops import (
    collapse_streams,
    decode_fp8,
    decode_mxfp4,
    expand_streams,
    final_collapse,
    fp8_roundtrip,
    hyper_mix,
    multimax,
    rms_norm,
    rotate_adjacent,
    rotate_split_leading,
    situ,
    vha_mix,
)


def _softmax_sink(scores, sink):
    return torch.cat((scores, sink[:, None]), dim=-1).softmax(-1)[..., :-1]


def _dot(q, k):
    return torch.einsum("hd,kd->hk", q, k)


def _weighted(probs, values):
    return torch.einsum("hk,kd->hd", probs, values)


def _idx_rotate(x, positions, width, theta, dtype):
    from .ops import rotary_frequencies
    freq = rotary_frequencies(width, theta).to(positions.device)
    angle = positions.float().unsqueeze(-1) * freq
    cos, sin = torch.cos(angle), torch.sin(angle)
    if positions.ndim == 1:
        if x.ndim == 4:
            cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
        elif x.ndim == 3:
            cos, sin = cos.unsqueeze(0), sin.unsqueeze(0)
    else:
        if x.ndim == 4:
            cos, sin = cos.unsqueeze(2), sin.unsqueeze(2)
        elif x.ndim == 3:
            cos, sin = cos.float().unsqueeze(-1), sin.float().unsqueeze(-1)
    lead = x[..., :width].float()
    first, second = lead.unflatten(-1, (2, width // 2)).unbind(-2)
    rotated = torch.stack((first * cos - second * sin, second * cos + first * sin), dim=-2).flatten(-2)
    out = torch.cat((rotated, x[..., width:].float()), dim=-1)
    return out.to(torch.bfloat16 if dtype == "bf16" else torch.float32)


def _idx_wht(x, dtype):
    y = x
    step = 1
    width = y.shape[-1]
    while step < width:
        groups = width // (2 * step)
        shaped = y.reshape(*y.shape[:-1], groups, 2, step)
        left, right = shaped[..., 0, :], shaped[..., 1, :]
        y = torch.stack((left + right, left - right), dim=-2).reshape(*y.shape[:-1], width)
        step *= 2
    return y / math.sqrt(width)


class PackedFP8Linear(nn.Module):
    """An E4M3 projection with 128x128 E8M0 tile scales."""

    def __init__(self, in_features, out_features, *, groups=1, round_input=True, output_fp32=False):
        super().__init__()
        if groups < 1 or out_features % groups:
            raise ValueError("Invalid grouped FP8 projection geometry")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.groups = int(groups)
        self.round_input = bool(round_input)
        self.output_fp32 = bool(output_fp32)
        self.register_buffer(
            "weight", torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn)
        )
        self.register_buffer(
            "scale",
            torch.empty((out_features + 127) // 128, (in_features + 127) // 128, dtype=torch.float8_e8m0fnu),
        )

    def decoded_weight(self):
        return decode_fp8(self.weight, self.scale)

    def forward(self, x):
        if self.groups == 1:
            values = fp8_roundtrip(x) if self.round_input else x
            y = F.linear(values.float(), self.decoded_weight())
            return y if self.output_fp32 else y.to(x.dtype)
        total = self.in_features * self.groups
        if x.shape[-1] != total:
            raise ValueError("Grouped FP8 input width differs from its geometry")
        whole = fp8_roundtrip(x) if self.round_input else x
        values = whole.unflatten(-1, (self.groups, self.in_features))
        weight = self.decoded_weight().unflatten(0, (self.groups, -1))
        outputs = []
        for group in range(self.groups):
            part = values[..., group, :]
            outputs.append(F.linear(part.float(), weight[group]))
        result = torch.stack(outputs, dim=-2).flatten(-2)
        return result if self.output_fp32 else result.to(x.dtype)


class PackedMXFP4Linear(nn.Module):
    """A packed E2M1 projection with one E8M0 factor per 32 inputs per row."""

    def __init__(self, in_features, out_features):
        super().__init__()
        if in_features % 32:
            raise ValueError("MXFP4 projection inputs must align with 32-value blocks")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer(
            "weight", torch.empty(out_features, in_features // 2, dtype=torch.uint8)
        )
        self.register_buffer(
            "scale", torch.empty(out_features, in_features // 32, dtype=torch.float8_e8m0fnu)
        )

    def decoded_weight(self):
        return decode_mxfp4(self.weight, self.scale)

    def forward(self, x):
        return F.linear(x.float(), self.decoded_weight())


class ErnieRMSNorm(nn.Module):
    def __init__(self, width, eps, dtype, *, weight_dtype=None):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.empty(width, dtype=weight_dtype or dtype))

    def forward(self, x, *, out_dtype=None):
        return rms_norm(x, self.weight, self.eps, out_dtype=out_dtype)


class ErnieLayerNorm(nn.Module):
    def __init__(self, width, eps, dtype):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.empty(width, dtype=dtype))
        self.bias = nn.Parameter(torch.empty(width, dtype=dtype))

    def forward(self, x):
        values = x.float()
        mean = values.mean(-1, keepdim=True)
        var = (values - mean).square().mean(-1, keepdim=True)
        return (values - mean) * torch.rsqrt(var + self.eps) * self.weight.float() + self.bias.float()


class ErnieHyperConnection(nn.Module):
    def __init__(self, hidden_size, streams, eps, norm_eps, iterations):
        super().__init__()
        self.streams = int(streams)
        self.eps = float(eps)
        self.norm_eps = float(norm_eps)
        self.iterations = int(iterations)
        mixes = self.streams * (self.streams + 2)
        self.fn = nn.Parameter(torch.empty(mixes, self.streams * hidden_size, dtype=torch.float32))
        self.base = nn.Parameter(torch.empty(mixes, dtype=torch.float32))
        self.scale = nn.Parameter(torch.empty(3, dtype=torch.float32))

    def forward(self, residual):
        return hyper_mix(
            residual, self.fn, self.base, self.scale, self.eps, self.norm_eps, self.iterations
        )


class ErnieFinalContract(nn.Module):
    def __init__(self, hidden_size, streams, eps, norm_eps):
        super().__init__()
        self.eps = float(eps)
        self.norm_eps = float(norm_eps)
        self.fn = nn.Parameter(torch.empty(streams, streams * hidden_size, dtype=torch.float32))
        self.base = nn.Parameter(torch.empty(streams, dtype=torch.float32))
        self.scale = nn.Parameter(torch.empty(1, dtype=torch.float32))

    def forward(self, residual):
        return final_collapse(
            residual, self.fn, self.base, self.scale, self.eps, self.norm_eps
        )


class ErnieRouter(nn.Module):
    def __init__(self, hidden_size, experts, selected, dtype):
        super().__init__()
        self.selected = int(selected)
        self.weight = nn.Parameter(torch.empty(experts, hidden_size, dtype=dtype))
        self.weight_1 = nn.Parameter(torch.empty(experts, hidden_size, dtype=dtype))
        self.e_score_correction_bias = nn.Parameter(torch.empty(experts, dtype=torch.float32))
        self.routed_scaling_factor = nn.Parameter(torch.empty(experts, dtype=torch.float32))

    def forward(self, x):
        values = x.float()
        scores = torch.sigmoid(F.linear(values, self.weight.float())) + torch.sigmoid(
            F.linear(values, self.weight_1.float())
        )
        combined = scores + self.e_score_correction_bias.float()
        order = torch.argsort(combined, dim=-1, descending=True, stable=True)
        indices = order[..., : self.selected]
        selected = torch.gather(scores, -1, indices)
        weights = selected / (selected.sum(-1, keepdim=True) + 1e-20)
        scale = self.routed_scaling_factor.float().expand_as(scores)
        weights = weights * torch.gather(scale, -1, indices)
        return indices, weights


class ErnieDenseMLP(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        hidden, intermediate = config.hidden_size, config.intermediate_size
        self.gate = PackedFP8Linear(hidden, intermediate)
        self.up = PackedFP8Linear(hidden, intermediate)
        self.down = PackedFP8Linear(intermediate, hidden)
        self.beta = float(config.activation_situ_beta)
        self.linear_beta = float(config.activation_situ_linear_beta)

    def forward(self, x):
        gate = self.gate(x)
        up = self.up(x)
        return self.down(situ(gate, up, self.beta, self.linear_beta))


class ErnieSharedExpert(nn.Module):
    def __init__(self, hidden, intermediate, dtype, *, beta=4.0, linear_beta=25.0):
        super().__init__()
        self.gate = PackedFP8Linear(hidden, intermediate)
        self.up = PackedFP8Linear(hidden, intermediate)
        self.down = PackedFP8Linear(intermediate, hidden)
        self.beta = float(beta)
        self.linear_beta = float(linear_beta)

    def forward(self, x):
        gate = self.gate(x)
        up = self.up(x)
        hidden = situ(gate, up, self.beta, self.linear_beta).float()
        return self.down(hidden).to(torch.bfloat16)


class ErnieExpert(nn.Module):
    def __init__(self, config):
        super().__init__()
        latent, intermediate = config.moe_latent_size, config.moe_intermediate_size
        self.gate = PackedMXFP4Linear(latent, intermediate)
        self.up = PackedMXFP4Linear(latent, intermediate)
        self.down = PackedMXFP4Linear(intermediate, latent)
        self.beta = float(config.activation_situ_beta)
        self.linear_beta = float(config.activation_situ_linear_beta)

    def forward(self, x):
        gate = self.gate(x).to(torch.bfloat16)
        up = self.up(x).to(torch.bfloat16)
        hidden = situ(gate, up, self.beta, self.linear_beta)
        return self.down(hidden.float()).to(torch.bfloat16)


class ErnieMoE(nn.Module):
    def __init__(self, config, dtype, *, experts=None, selected=None):
        super().__init__()
        hidden = config.hidden_size
        latent = config.moe_latent_size
        intermediate = config.moe_intermediate_size
        count = config.n_routed_experts if experts is None else experts
        selected = config.num_experts_per_tok if selected is None else selected
        self.router = ErnieRouter(hidden, count, selected, dtype)
        self.experts = nn.ModuleList(ErnieExpert(config) for _ in range(count))
        self.shared_experts = ErnieSharedExpert(
            hidden,
            intermediate,
            dtype,
            beta=config.activation_situ_beta,
            linear_beta=config.activation_situ_linear_beta,
        )
        self.fc1_latent_proj = PackedFP8Linear(hidden, latent)
        self.fc2_latent_proj = PackedFP8Linear(latent, hidden)
        self.latent_norm = ErnieRMSNorm(latent, config.rms_norm_eps, dtype)

    def forward(self, x):
        hidden = x.shape[-1]
        batch_shape = x.shape[:-1]
        flat = x.reshape(-1, hidden)
        indices, weights = self.router(flat)
        latent = self.fc1_latent_proj(flat)
        accumulator = torch.zeros_like(latent, dtype=torch.float32)
        for expert in range(len(self.experts)):
            mask = indices == expert
            if not mask.any():
                continue
            rows, slots = torch.where(mask)
            outputs = self.experts[expert](latent[rows]).float()
            combined = weights[rows, slots].unsqueeze(-1)
            accumulator.index_add_(0, rows, outputs * combined)
        rounded = accumulator.to(torch.bfloat16)
        normalized = self.latent_norm(rounded)
        back = self.fc2_latent_proj(normalized)
        shared = self.shared_experts(flat)
        return (back.float() + shared.float()).to(torch.bfloat16).reshape(*batch_shape, hidden)


class ErnieCompressor(nn.Module):
    def __init__(self, hidden, head_dim, eps, ratio, rope_width, dtype):
        super().__init__()
        self.ratio = int(ratio)
        self.rope_width = int(rope_width)
        self.eps = float(eps)
        self.wkv = nn.Linear(hidden, head_dim, bias=False, dtype=dtype)
        self.wgate = nn.Linear(hidden, head_dim, bias=False, dtype=dtype)
        self.ape = nn.Parameter(torch.empty(int(ratio), head_dim, dtype=torch.float32))
        self.norm = ErnieRMSNorm(head_dim, eps, dtype, weight_dtype=torch.float32)

    def forward(self, hidden, positions, state, *, theta, yarn):
        values = F.linear(hidden, self.wkv.weight)
        gates = F.linear(hidden, self.wgate.weight)
        gates = gates + self.ape[(positions.to(torch.long) % self.ape.shape[0])]
        for index in range(hidden.shape[1]):
            value = values[:, index : index + 1]
            gate = gates[:, index : index + 1]
            if state.pending_values is None:
                state.pending_values = value.clone()
                state.pending_gates = gate.clone()
                state.pending_start = int(positions[index].item())
            else:
                state.pending_values = torch.cat((state.pending_values, value), dim=1)
                state.pending_gates = torch.cat((state.pending_gates, gate), dim=1)
            if state.pending_values.shape[1] == self.ratio:
                pval = state.pending_values
                pgate = state.pending_gates
                pv = pval.float()
                pg = pgate.float()
                weights = pg.softmax(dim=1)
                summary = (pv * weights).sum(dim=1)
                summary = summary.to(torch.bfloat16).float()
                summary = rms_norm(
                    summary, self.norm.weight, self.eps, out_dtype=torch.bfloat16
                )
                start = state.pending_start
                summary = rotate_adjacent(
                    summary, torch.tensor([start], device=summary.device), self.rope_width,
                    theta, yarn=yarn,
                )
                summary = summary.to(torch.bfloat16)
                block_index = start // self.ratio
                state.summaries.append((block_index, summary[0]))
                state.pending_values = None
                state.pending_gates = None
                state.pending_start = start + self.ratio

class ErnieHCAAttention(nn.Module):
    def __init__(self, config, dtype, *, compressor=True):
        super().__init__()
        hidden = config.hidden_size
        self.heads = int(config.num_attention_heads)
        self.head_dim = int(config.head_dim)
        self.rope_width = int(config.qk_rope_head_dim)
        self.rope_theta = float(config.compress_rope_theta)
        self.yarn = (
            float(config.rope_yarn_original_max_position_embeddings),
            float(config.rope_yarn_factor),
            float(config.rope_yarn_beta_fast),
            float(config.rope_yarn_beta_slow),
        )
        self.eps = float(config.rms_norm_eps)
        self.window = int(config.sliding_window)
        self.groups = int(config.o_groups)
        self.o_rank = int(config.o_lora_rank)
        self.q_rank = int(config.q_lora_rank)
        if self.heads % self.groups:
            raise ValueError("o_groups must divide attention heads")
        self.vha_rank = max(1, int(config.head_dim) // 32)
        self.beta = float(config.activation_situ_beta)
        self.linear_beta = float(config.activation_situ_linear_beta)
        self.wq_a = PackedFP8Linear(hidden, self.q_rank)
        self.q_norm = ErnieRMSNorm(self.q_rank, self.eps, dtype)
        self.wq_b = PackedFP8Linear(self.q_rank, self.heads * self.head_dim)
        self.wkv = PackedFP8Linear(hidden, self.head_dim)
        self.kv_norm = ErnieRMSNorm(self.head_dim, self.eps, dtype)
        per_group = self.heads // self.groups
        self.wo_a = PackedFP8Linear(
            per_group * self.head_dim, self.groups * self.o_rank, groups=self.groups
        )
        self.wo_b = PackedFP8Linear(self.groups * self.o_rank, hidden)
        self.gate = PackedFP8Linear(self.q_rank, self.groups * self.o_rank)
        self.vha_u = nn.Parameter(torch.empty(self.heads, self.vha_rank, dtype=dtype))
        self.vha_v = nn.Parameter(torch.empty(self.heads, self.vha_rank, dtype=dtype))
        self.attn_sink = nn.Parameter(torch.empty(self.heads, dtype=torch.float32))
        self.compressor = None
        if compressor:
            self.compressor = ErnieCompressor(
                hidden, self.head_dim, self.eps, 128, self.rope_width, dtype
            )

    def forward(self, hidden, positions, state):
        batch, length, _ = hidden.shape
        q_latent = self.wq_a(hidden)
        q_normed = self.q_norm(q_latent)
        query = self.wq_b(q_normed).reshape(batch, length, self.heads, self.head_dim)
        query = rms_norm(query, None, self.eps, out_dtype=query.dtype)
        query = rotate_adjacent(
            query, positions, self.rope_width, self.rope_theta, yarn=self.yarn
        )
        key_value = self.kv_norm(self.wkv(hidden))
        key_value = rotate_adjacent(
            key_value, positions, self.rope_width, self.rope_theta, yarn=self.yarn
        )
        gate = torch.sigmoid(self.gate(q_normed))
        if self.compressor is not None:
            self.compressor(hidden, positions, state, theta=self.rope_theta, yarn=self.yarn)
        raw_values = []
        raw_positions = list(state.raw_positions)
        if state.raw is not None:
            raw_values = [state.raw[i] for i in range(state.raw.shape[0])]
        outputs = []
        scale = math.sqrt(self.head_dim)
        for token in range(length):
            position = int(positions[token].item())
            raw_values.append(key_value[0, token])
            raw_positions.append(position)
            start = max(0, position - self.window + 1)
            candidates = [
                value.float() for pos, value in zip(raw_positions, raw_values) if pos >= start
            ]
            for block, summary in state.summaries:
                end = (block + 1) * self.compressor.ratio - 1
                if end <= position:
                    candidates.append(summary.float())
            values = torch.stack(candidates, dim=0)
            scores = _dot(query[0, token].float(), values) / scale
            probs = _softmax_sink(scores, self.attn_sink)
            attended = _weighted(probs, values).to(query.dtype)
            mixed = vha_mix(attended, self.vha_u, self.vha_v)
            mixed = rotate_adjacent(
                mixed, torch.tensor(position, device=mixed.device), self.rope_width,
                self.rope_theta, yarn=self.yarn, inverse=True,
            )
            grouped = self.wo_a(mixed.reshape(1, self.heads * self.head_dim))
            gated = (grouped[0].float() * gate[0, token].float()).to(query.dtype)
            outputs.append(self.wo_b(gated.unsqueeze(0))[0])
        keep = min(self.window, len(raw_values))
        state.raw_positions = raw_positions[-keep:]
        state.raw = torch.stack(raw_values[-keep:], dim=0).to(query.dtype)
        return torch.stack(outputs, dim=0).unsqueeze(0)

class ErnieIndexer(nn.Module):
    def __init__(self, config, dtype, q_rank, theta):
        super().__init__()
        self.heads = int(config.index_n_heads)
        self.head_dim = int(config.index_head_dim)
        self.topk = int(config.index_topk)
        self.rope_width = int(config.qk_rope_head_dim)
        self.eps = float(config.rms_norm_eps)
        self.rope_theta = float(theta)
        self.wq_b = PackedFP8Linear(q_rank, self.heads * self.head_dim)
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False, dtype=dtype)
        self.k_norm = ErnieLayerNorm(self.head_dim, self.eps, dtype)
        self.weights_proj = nn.Linear(config.hidden_size, self.heads, bias=False, dtype=dtype)
        self.scale = 1.0 / math.sqrt(self.heads * self.head_dim)

    def forward(self, hidden, q_normed, positions):
        batch, length, _ = hidden.shape
        q = self.wq_b(q_normed).reshape(batch, length, self.heads, self.head_dim)
        q = _idx_rotate(q, positions, min(self.rope_width, self.head_dim), self.rope_theta, "bf16")
        q = _idx_wht(q, "bf16")
        k = F.linear(hidden.float(), self.wk.weight.float())
        k = F.layer_norm(
            k.to(torch.bfloat16), (self.head_dim,), self.k_norm.weight, self.k_norm.bias, self.eps
        ).float()
        k = k.to(torch.bfloat16)
        k = _idx_rotate(k, positions, min(self.rope_width, self.head_dim), self.rope_theta, "bf16")
        k = _idx_wht(k, "bf16")
        weights = self.weights_proj(hidden)
        weights = weights * (1.0 / math.sqrt(self.heads * self.head_dim))
        weights = weights.float()
        return q, k, weights

class ErnieMLAAttention(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        hidden = config.hidden_size
        self.heads = int(config.hybrid_mla_num_attention_heads)
        self.head_dim = int(config.head_dim)
        self.plain = int(config.hybrid_mla_qk_nope_head_dim)
        self.rope_width = int(config.hybrid_mla_qk_rope_head_dim)
        self.value_dim = int(config.hybrid_mla_v_head_dim)
        self.kv_rank = int(config.hybrid_mla_kv_lora_rank)
        self.q_rank = int(config.hybrid_mla_q_lora_rank)
        self.rope_theta = float(config.rope_theta)
        self.eps = float(config.rms_norm_eps)
        self.window = int(config.sliding_window)
        self.vha_rank = max(1, int(config.head_dim) // 32)
        self.wq_a = PackedFP8Linear(hidden, self.q_rank)
        self.q_norm = ErnieRMSNorm(self.q_rank, self.eps, dtype)
        self.wq_b = PackedFP8Linear(self.q_rank, self.heads * (self.plain + self.rope_width))
        self.wkv_a = PackedFP8Linear(hidden, self.kv_rank + self.rope_width)
        self.kv_norm = ErnieRMSNorm(self.kv_rank, self.eps, dtype)
        self.wkv_b = PackedFP8Linear(
            self.kv_rank, self.heads * (self.plain + self.value_dim),
            round_input=False, output_fp32=True,
        )
        self.wo_b = PackedFP8Linear(self.heads * self.value_dim, hidden)
        self.gate = PackedFP8Linear(self.q_rank, self.heads * self.value_dim)
        self.vha_u = nn.Parameter(torch.empty(self.heads, self.vha_rank, dtype=dtype))
        self.vha_v = nn.Parameter(torch.empty(self.heads, self.vha_rank, dtype=dtype))
        self.attn_sink = nn.Parameter(torch.empty(self.heads, dtype=torch.float32))
        self.indexer = ErnieIndexer(config, dtype, self.q_rank, self.rope_theta)

    def forward(self, hidden, positions, state):
        batch, length, _ = hidden.shape
        q_latent = self.wq_a(hidden)
        q_normed = self.q_norm(q_latent)
        q_b = self.wq_b(q_normed).reshape(batch, length, self.heads, self.plain + self.rope_width)
        q_b = rotate_adjacent(
            q_b, positions, self.rope_width, self.rope_theta
        )
        q_plain = q_b[..., : self.plain]
        q_rope = q_b[..., self.plain :]
        kv_a = self.wkv_a(hidden)
        latent = kv_a[..., : self.kv_rank]
        k_rope = rotate_adjacent(
            kv_a, positions, self.rope_width, self.rope_theta
        )[..., -self.rope_width :]
        latent_norm = self.kv_norm(latent)
        gate = torch.sigmoid(self.gate(q_normed))
        q_index, k_index, index_weights = self.indexer(hidden, q_normed, positions)
        previous_latent = None if state.latent is None else state.latent
        previous_rotary = None if state.rotary is None else state.rotary
        previous_index = None if state.index_key is None else state.index_key
        expanded = self.wkv_b(latent_norm).reshape(
            batch, length, self.heads, self.plain + self.value_dim
        )
        chunk_latent = latent_norm[0]
        chunk_rotary = k_rope[0]
        chunk_index = k_index[0]
        if previous_latent is None:
            combined_latent = chunk_latent
            combined_rotary = chunk_rotary
            combined_index = chunk_index
        else:
            combined_latent = torch.cat((previous_latent, chunk_latent), dim=0)
            combined_rotary = torch.cat((previous_rotary, chunk_rotary), dim=0)
            combined_index = torch.cat((previous_index, chunk_index), dim=0)
        outputs = []
        denominator = math.sqrt(self.plain + self.rope_width)
        for token in range(length):
            position = int(positions[token].item())
            old_count = max(0, position - self.window + 1)
            if old_count > 0:
                qv = q_index[0, token].float()
                kv = combined_index[:old_count].float()
                dots = torch.einsum("hd,kd->kh", qv, kv)
                w = index_weights[0, token].float().unsqueeze(0)
                scores = (dots.relu().float() * w.float()).sum(-1)
                order = torch.argsort(scores, descending=True, stable=True)
                selected = order[: self.indexer.topk]
            else:
                selected = torch.empty(0, dtype=torch.long, device=hidden.device)
            local_start = max(0, position - self.window + 1)
            chosen = torch.cat((
                selected,
                torch.arange(local_start, position + 1, device=hidden.device),
            )).long()
            latents = combined_latent[chosen]
            rotary = combined_rotary[chosen]
            if previous_latent is None:
                kv = expanded[0, chosen]
            else:
                kv = self.wkv_b(latents.unsqueeze(0))[0].reshape(
                    chosen.numel(), self.heads, self.plain + self.value_dim
                )
            key_plain = kv[..., : self.plain]
            value = kv[..., self.plain :]
            qp = q_plain[0, token].float()
            qr = q_rope[0, token].float()
            kp = key_plain.float()
            kr = rotary.float()
            plain_scores = torch.einsum("hd,khd->hk", qp, kp)
            rope_scores = torch.einsum("hd,kd->hk", qr, kr)
            scores = (plain_scores + rope_scores) / denominator
            probs = _softmax_sink(scores, self.attn_sink)
            attended = torch.einsum("hk,khd->hd", probs, value.float()).to(hidden.dtype)
            mixed = vha_mix(attended, self.vha_u, self.vha_v)
            gated = (mixed.flatten().float() * gate[0, token].float()).to(hidden.dtype)
            outputs.append(self.wo_b(gated.unsqueeze(0))[0])
        state.latent = combined_latent
        state.rotary = combined_rotary
        state.index_key = combined_index
        return torch.stack(outputs, dim=0).unsqueeze(0)


class ErnieDraftAttention(ErnieHCAAttention):
    def __init__(self, config, dtype):
        super().__init__(config, dtype, compressor=False)
        # Draft attention uses ordinary, unscaled rotary frequencies.
        self.rope_theta = float(config.rope_theta)
        self.yarn = None

    def accepted_kv(self, context, positions):
        key_value = self.kv_norm(self.wkv(context))
        key_value = rotate_adjacent(
            key_value, positions, self.rope_width, self.rope_theta
        )
        return key_value[:, -self.window :]

    def forward(self, hidden, positions, state=None, *, accepted=None):
        batch, length, _ = hidden.shape
        q_latent = self.wq_a(hidden)
        q_normed = self.q_norm(q_latent)
        query = self.wq_b(q_normed).reshape(batch, length, self.heads, self.head_dim)
        query = rms_norm(query, None, self.eps, out_dtype=query.dtype)
        query = rotate_adjacent(
            query, positions, self.rope_width, self.rope_theta
        )
        key_value = self.kv_norm(self.wkv(hidden))
        key_value = rotate_adjacent(
            key_value, positions, self.rope_width, self.rope_theta
        )
        bank = key_value if accepted is None else torch.cat((accepted, key_value), dim=1)
        bankf = bank.float()
        gate = torch.sigmoid(self.gate(q_normed))
        outputs = []
        scale = math.sqrt(self.head_dim)
        for token in range(length):
            scores = torch.einsum(
                "hd,kd->hk", query[0, token].float(), bankf[0]
            ) / scale
            probs = torch.cat(
                (scores, self.attn_sink[:, None]), dim=-1
            ).softmax(-1)[..., :-1]
            attended = torch.einsum("hk,kd->hd", probs, bankf[0]).to(query.dtype)
            mixed = vha_mix(attended, self.vha_u, self.vha_v)
            mixed = rotate_adjacent(
                mixed,
                torch.tensor(int(positions[token]), device=mixed.device),
                self.rope_width,
                self.rope_theta,
                inverse=True,
            )
            grouped = self.wo_a(mixed.reshape(1, self.heads * self.head_dim))
            gated = (grouped[0].float() * gate[0, token].float()).to(query.dtype)
            outputs.append(self.wo_b(gated.unsqueeze(0))[0])
        return torch.stack(outputs, dim=0).unsqueeze(0)
