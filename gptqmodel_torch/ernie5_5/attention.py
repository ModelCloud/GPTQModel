# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Attention, compression, indexing, and cache state for ERNIE 5.5."""

import copy
import math
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

from .layers import ErniePackedLinear, ErnieRMSNorm


@dataclass
class HcaState:
    length: int = 0
    window: torch.Tensor | None = None
    window_size: int = 0
    compressed: torch.Tensor | None = None
    block_ends: list[int] = field(default_factory=list)
    pending_start: int = 0
    pending_values: torch.Tensor | None = None
    pending_gates: torch.Tensor | None = None
    block_raw: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)

    def truncate(self, length, ratio):
        if length >= self.length:
            return
        if length < 0:
            raise ValueError("ERNIE cache rollback target cannot be negative")
        window = self.window
        if self.window is not None:
            start = self.length - self.window.shape[0]
            needed = min(length, max(0, self.window_size - 1))
            if needed and length - needed < start:
                raise ValueError("ERNIE HCA rollback cannot reconstruct the sliding attention window")
            if length <= start:
                window = None
            else:
                window = self.window[: length - start].clone()
        keep = 0
        while keep < len(self.block_ends) and self.block_ends[keep] < length:
            keep += 1
        compressed = self.compressed[:keep].clone() if self.compressed is not None and keep else None
        remainder = length % ratio
        pending_start = length
        pending_values = None
        pending_gates = None
        if remainder:
            block_start = length - remainder
            if self.pending_values is not None and self.pending_start == block_start:
                pending_start = block_start
                pending_values = self.pending_values[:remainder].clone()
                pending_gates = self.pending_gates[:remainder].clone()
            elif block_start in self.block_raw:
                values, gates = self.block_raw[block_start]
                pending_start = block_start
                pending_values = values[:remainder].clone()
                pending_gates = gates[:remainder].clone()
            else:
                raise ValueError("ERNIE HCA rollback cannot reconstruct the partial compression block")
        self.window = window
        self.compressed = compressed
        self.block_ends = self.block_ends[:keep]
        self.pending_start = pending_start
        self.pending_values = pending_values
        self.pending_gates = pending_gates
        self.block_raw = {
            start: pair for start, pair in self.block_raw.items() if start < length
        }
        self.length = length


@dataclass
class MlaState:
    length: int = 0
    latent: torch.Tensor | None = None
    k_pe: torch.Tensor | None =None
    index_keys: torch.Tensor | None =None

    def truncate(self, length):
        if length >= self.length:
            return
        if length < 0:
            raise ValueError("ERNIE cache rollback target cannot be negative")
        if self.latent is not None:
            self.latent = self.latent[:length].clone() if length else None
        if self.k_pe is not None:
            self.k_pe = self.k_pe[:length].clone() if length else None
        if self.index_keys is not None:
            self.index_keys = self.index_keys[:length].clone() if length else None
        self.length = length


@dataclass
class RowCache:
    layers: list
    length: int = 0


class ErnieCache:
    def __init__(self, ratios, batch_size=None):
        self.ratios = tuple(ratios)
        self.rows: list[RowCache] = []
        if batch_size is not None:
            self.resize(batch_size)

    def resize(self, batch_size):
        if batch_size < 1:
            raise ValueError("ERNIE cache batch size must be positive")
        if self.rows:
            if len(self.rows) != batch_size:
                raise ValueError("ERNIE cache batch size differs from the input")
            return
        for _ in range(batch_size):
            states = [MlaState() if ratio == -2 else HcaState() for ratio in self.ratios]
            self.rows.append(RowCache(states))

    @property
    def batch_size(self):
        return len(self.rows)

    def get_seq_length(self, layer_idx=0):
        if not self.rows:
            return 0
        if layer_idx < 0 or layer_idx >= len(self.ratios):
            raise IndexError("ERNIE cache layer index is out of range")
        return max(row.layers[layer_idx].length for row in self.rows)

    def snapshot(self):
        return copy.deepcopy(self.rows)

    def restore(self, snapshot):
        self.rows = copy.deepcopy(snapshot)

    def reorder_cache(self, beam_idx):
        if beam_idx.ndim != 1 or beam_idx.numel() != len(self.rows):
            raise ValueError("ERNIE beam index must match the cache batch")
        if any(index < 0 or index >= len(self.rows) for index in beam_idx.tolist()):
            raise ValueError("ERNIE beam index is out of range")
        selected = [copy.deepcopy(self.rows[int(index)]) for index in beam_idx.tolist()]
        self.rows = selected

    def rollback(self, lengths):
        if len(lengths) != len(self.rows):
            raise ValueError("ERNIE rollback lengths must match the cache batch")
        snapshot = self.snapshot()
        try:
            for row, target in zip(self.rows, lengths, strict=True):
                if target < 0 or target > row.length:
                    raise ValueError("ERNIE rollback target is outside the cached prefix")
                for state, ratio in zip(row.layers, self.ratios, strict=True):
                    if ratio == -2:
                        state.truncate(target)
                    else:
                        state.truncate(target, ratio)
                row.length = target
        except Exception:
            self.restore(snapshot)
            raise

    def crop(self, tokens_to_remove):
        if tokens_to_remove < 0:
            raise ValueError("ERNIE crop count cannot be negative")
        targets = [max(0, row.length - tokens_to_remove) for row in self.rows]
        self.rollback(targets)

    def reset(self):
        self.rows.clear()


class ErnieRotary:
    def __init__(self, width, theta, scaling=None):
        if width % 2:
            raise ValueError("ERNIE rotary width must be even")
        self.width = width
        self.theta = float(theta)
        self.scaling = scaling

    def __call__(self, positions):
        positions = positions.float()
        power = torch.arange(0, self.width, 2, dtype=torch.float32, device=positions.device) / self.width
        frequency = self.theta ** (-power)
        if self.scaling is not None:
            original = float(self.scaling["original_max_position_embeddings"])
            factor = float(self.scaling["factor"])
            fast = float(self.scaling["beta_fast"])
            slow = float(self.scaling["beta_slow"])
            log_base = self.width / (2.0 * math.log(self.theta))
            low = max(0, math.floor(log_base * math.log(original / (2.0 * math.pi * fast))))
            high = min(self.width - 1, math.ceil(log_base * math.log(original / (2.0 * math.pi * slow))))
            ramp = ((power * (self.width / 2.0) - low) / max(high - low, 1e-3)).clamp(0.0, 1.0)
            frequency = frequency * (1.0 - ramp + ramp / factor)
        angles = positions.unsqueeze(-1) * frequency
        return angles.cos(), angles.sin()


def interleaved_rotate(x, cos, sin, width, *, inverse=False):
    if x.ndim == 3:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    elif x.ndim == 4:
        cos = cos.unsqueeze(0).unsqueeze(-2)
        sin = sin.unsqueeze(0).unsqueeze(-2)
    if inverse:
        sin = -sin
    tail = x[..., -width:].float()
    real, imag = tail.unflatten(-1, (-1, 2)).unbind(-1)
    rotated = torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1)
    return torch.cat((x[..., :-width], rotated.flatten(-2).to(x.dtype)), dim=-1)


def neox_rotate(x, cos, sin, width):
    if x.ndim == 3:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    elif x.ndim == 4:
        cos = cos.unsqueeze(0).unsqueeze(-2)
        sin = sin.unsqueeze(0).unsqueeze(-2)
    half = width // 2
    head = x[..., :width].float()
    first, second = head[..., :half], head[..., half:]
    rotated = torch.cat(
        (first * cos - second * sin, second * cos + first * sin),
        dim=-1,
    )
    return torch.cat((rotated.to(x.dtype), x[..., width:]), dim=-1)


def hadamard_transform(x):
    width = x.shape[-1]
    if width < 1 or width & (width - 1):
        raise ValueError("ERNIE indexer Hadamard width must be a power of two")
    values = x
    step = 1
    while step < width:
        values = values.reshape(*values.shape[:-1], width // (2 * step), 2, step)
        left = values[..., 0, :]
        right = values[..., 1, :]
        values = torch.stack((left + right, left - right), dim=-2).reshape(*x.shape)
        step *= 2
    return values / math.sqrt(width)


def vha_mix(heads, u, v):
    latent = torch.einsum("hr,thd->trd", u.float(), heads.float())
    mixed = heads.float() + torch.einsum("hr,trd->thd", v.float(), latent)
    return mixed.to(heads.dtype)


class ErnieCompressor(nn.Module):
    _RAW_BLOCK_HISTORY = 4

    def __init__(self, config, dtype):
        super().__init__()
        self.ratio = 128
        self.dtype = dtype
        self.head_dim = config.head_dim
        self.rope_width = config.qk_rope_head_dim
        self.rope = ErnieRotary(self.rope_width, config.compress_rope_theta, config.compress_rope_parameters)
        self.wkv = nn.Linear(config.hidden_size, self.head_dim, bias=False, dtype=dtype)
        self.wgate = nn.Linear(config.hidden_size, self.head_dim, bias=False, dtype=dtype)
        self.ape = nn.Parameter(torch.empty(self.ratio, self.head_dim, dtype=torch.float32))
        self.norm = ErnieRMSNorm(self.head_dim, config.rms_norm_eps, dtype, weight_dtype=torch.float32)

    def project(self, hidden, positions):
        values = F.linear(hidden, self.wkv.weight).float()
        gates = F.linear(hidden, self.wgate.weight).float()
        gates = gates + self.ape[positions % self.ratio]
        return values, gates

    def complete(self, values, gates, start, state):
        if state.pending_values is not None:
            values = torch.cat((state.pending_values, values), dim=0)
            gates = torch.cat((state.pending_gates, gates), dim=0)
            pending_start = state.pending_start
        else:
            pending_start = start
        count = values.shape[0] // self.ratio
        for block in range(count):
            lo = block * self.ratio
            hi = lo + self.ratio
            block_values = values[lo:hi]
            block_gates = gates[lo:hi]
            weights = block_gates.softmax(dim=0)
            pooled = (block_values * weights).sum(dim=0, keepdim=True)
            normalized = self.norm(pooled.to(self.dtype))
            block_start = pending_start + lo
            positions = torch.tensor([block_start], dtype=torch.long, device=normalized.device)
            cos, sin = self.rope(positions)
            rotated = interleaved_rotate(normalized, cos, sin, self.rope_width)
            if state.compressed is None:
                state.compressed = rotated.clone()
            else:
                state.compressed = torch.cat((state.compressed, rotated.to(state.compressed.dtype)), dim=0)
            state.block_ends.append(block_start + self.ratio - 1)
            state.block_raw[block_start] = (block_values.clone(), block_gates.clone())
            if len(state.block_raw) > self._RAW_BLOCK_HISTORY:
                oldest = sorted(state.block_raw)[0]
                del state.block_raw[oldest]
        stop = count * self.ratio
        if stop < values.shape[0]:
            state.pending_start = pending_start + stop
            state.pending_values = values[stop:].clone()
            state.pending_gates = gates[stop:].clone()
        else:
            state.pending_start = pending_start + stop
            state.pending_values = None
            state.pending_gates = None


class ErnieHcaAttention(nn.Module):
    def __init__(self, config, dtype, *, compressor=True, theta=None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.rope_width = config.qk_rope_head_dim
        self.window = config.sliding_window
        self.groups = config.o_groups
        self.rank = config.o_lora_rank
        self.eps = config.rms_norm_eps
        rope_theta = config.compress_rope_theta if theta is None else theta
        self.rope = ErnieRotary(
            self.rope_width,
            rope_theta,
            config.compress_rope_parameters if compressor else None,
        )
        self.wq_a = ErniePackedLinear(config.hidden_size, config.q_lora_rank)
        self.q_norm = ErnieRMSNorm(config.q_lora_rank, config.rms_norm_eps, dtype)
        self.wq_b = ErniePackedLinear(config.q_lora_rank, self.heads * self.head_dim)
        self.gate = ErniePackedLinear(config.q_lora_rank, self.groups * self.rank)
        self.wkv = ErniePackedLinear(config.hidden_size, self.head_dim)
        self.kv_norm = ErnieRMSNorm(self.head_dim, config.rms_norm_eps, dtype)
        self.wo_a = ErniePackedLinear(
            self.head_dim * self.heads // self.groups,
            self.groups * self.rank,
            groups=self.groups,
        )
        self.wo_b = ErniePackedLinear(self.groups * self.rank, config.hidden_size)
        self.attn_sink = nn.Parameter(torch.empty(self.heads, dtype=torch.float32))
        self.vha_u = nn.Parameter(torch.empty(self.heads, self.heads // 4, dtype=dtype))
        self.vha_v = nn.Parameter(torch.empty(self.heads, self.heads // 4, dtype=dtype))
        self.compressor = ErnieCompressor(config, dtype) if compressor else None

    def _kv(self, hidden, positions):
        cos, sin = self.rope(positions)
        kv = self.kv_norm(self.wkv(hidden))
        return interleaved_rotate(kv, cos, sin, self.rope_width), cos, sin

    def context_kv(self, hidden, positions):
        return self._kv(hidden, positions)[0]

    def forward(self, hidden, positions, state, context=None):
        cos, sin = self.rope(positions)
        residual = self.q_norm(self.wq_a(hidden))
        query = self.wq_b(residual).reshape(hidden.shape[0], self.heads, self.head_dim)
        query = query.float() * torch.rsqrt(query.float().square().mean(dim=-1, keepdim=True) + self.eps)
        query = query.to(hidden.dtype)
        query = interleaved_rotate(query, cos, sin, self.rope_width)
        gate = self.gate(residual)
        kv = self.kv_norm(self.wkv(hidden))
        kv = interleaved_rotate(kv, cos, sin, self.rope_width)

        length = state.length
        previous = state.window
        if previous is not None:
            raw = torch.cat((previous, kv), dim=0)
        else:
            raw = kv
        if self.compressor is not None:
            values, gates = self.compressor.project(hidden, positions)
            self.compressor.complete(values, gates, length, state)

        compressed = state.compressed
        block_ends = torch.tensor(state.block_ends, dtype=torch.long, device=hidden.device)
        attended = self._attend(query, raw, length, positions, compressed, block_ends)
        kept = raw[-self.window :].clone()
        state.window = kept
        state.window_size = self.window
        state.length = length + hidden.shape[0]

        mixed = vha_mix(attended, self.vha_u, self.vha_v)
        mixed = interleaved_rotate(mixed, cos, sin, self.rope_width, inverse=True)
        grouped = mixed.reshape(mixed.shape[0], self.groups, -1)
        projected = self.wo_a(grouped)
        projected = projected * torch.sigmoid(gate.float()).to(projected.dtype)
        return self.wo_b(projected)

    def _attend(self, query, raw, length, positions, compressed, block_ends):
        width = self.window
        raw_len = raw.shape[0]
        padded = F.pad(raw, (0, 0, width - 1, 0))
        windows = padded.unfold(0, width, 1).transpose(-1, -2)
        old_len = raw_len - query.shape[0]
        local = windows[old_len : old_len + query.shape[0]]
        raw_indices = torch.arange(old_len, old_len + query.shape[0], device=query.device)[:, None]
        offsets = torch.arange(width, device=query.device)[None, :]
        local_orig = raw_indices - width + 1 + offsets
        local_valid = local_orig >= 0
        absolute_positions = positions
        outputs = []
        chunk = 16
        for start in range(0, query.shape[0], chunk):
            stop = min(start + chunk, query.shape[0])
            q = query[start:stop].float()
            keys = local[start:stop].float()
            mask = local_valid[start:stop]
            scores = torch.einsum("thd,twd->thw", q, keys) * (self.head_dim ** -0.5)
            scores = scores.masked_fill(~mask[:, None, :], -torch.inf)
            if compressed is not None and compressed.shape[0]:
                comp = compressed.float()
                comp_scores = torch.einsum("thd,sd->ths", q, comp) * (self.head_dim ** -0.5)
                visible = block_ends.unsqueeze(0) <= absolute_positions[start:stop].unsqueeze(1)
                comp_scores = comp_scores.masked_fill(~visible[:, None, :], -torch.inf)
                all_scores = torch.cat((scores, comp_scores), dim=-1)
            else:
                comp_scores = None
                all_scores = scores
            sink = self.attn_sink.float().expand(all_scores.shape[0], -1).unsqueeze(-1)
            probabilities = torch.cat((all_scores, sink), dim=-1).softmax(dim=-1)
            local_probs = probabilities[..., : width]
            attended = torch.einsum("thw,twd->thd", local_probs, keys)
            if comp_scores is not None:
                comp_probs = probabilities[..., width : width + compressed.shape[0]]
                attended = attended + torch.einsum("ths,sd->thd", comp_probs, comp)
            outputs.append(attended.to(query.dtype))
        return torch.cat(outputs, dim=0)


class ErnieIndexer(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        self.heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_width = config.mla_qk_rope_head_dim
        self.rope = ErnieRotary(self.rope_width, config.rope_theta)
        self.wq_b = ErniePackedLinear(config.mla_q_lora_rank, self.heads * self.head_dim)
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False, dtype=dtype)
        self.weights_proj = nn.Linear(config.hidden_size, self.heads, bias=False, dtype=dtype)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=config.rms_norm_eps, dtype=dtype)
        self.scale = (self.heads * self.head_dim) ** -0.5

    def transform(self, values, positions, *, neox):
        cos, sin = self.rope(positions)
        if neox:
            rotated = neox_rotate(values, cos, sin, self.rope_width)
        else:
            rotated = interleaved_rotate(values, cos, sin, self.rope_width)
        return hadamard_transform(rotated)

    def forward(self, hidden, residual, positions, state):
        query = self.wq_b(residual).reshape(hidden.shape[0], self.heads, self.head_dim)
        query = self.transform(query, positions, neox=True)
        keys = self.k_norm(self.wk(hidden))
        keys = self.transform(keys, positions, neox=True)
        weights = self.weights_proj(hidden).float() * self.scale
        state.index_keys = keys if state.index_keys is None else torch.cat((state.index_keys, keys), dim=0)
        return query, weights


class ErnieMlaAttention(nn.Module):
    def __init__(self, config, dtype):
        super().__init__()
        self.heads = config.mla_attention_heads
        self.nope_dim = config.mla_qk_nope_head_dim
        self.rope_width = config.mla_qk_rope_head_dim
        self.v_dim = config.mla_v_head_dim
        self.kv_dim = config.mla_kv_lora_rank
        self.q_dim = config.mla_q_lora_rank
        self.window = config.sliding_window
        self.topk = config.index_topk
        self.rope = ErnieRotary(self.rope_width, config.rope_theta)
        self.wq_a = ErniePackedLinear(config.hidden_size, self.q_dim)
        self.q_norm = ErnieRMSNorm(self.q_dim, config.rms_norm_eps, dtype)
        self.wq_b = ErniePackedLinear(self.q_dim, self.heads * (self.nope_dim + self.rope_width))
        self.gate = ErniePackedLinear(self.q_dim, self.heads * self.v_dim)
        self.wkv_a = ErniePackedLinear(config.hidden_size, self.kv_dim + self.rope_width)
        self.kv_norm = ErnieRMSNorm(self.kv_dim, config.rms_norm_eps, dtype)
        self.wkv_b = ErniePackedLinear(
            self.kv_dim,
            self.heads * (self.nope_dim + self.v_dim),
            groups=self.heads,
            rounded_input=False,
        )
        self.wo_b = ErniePackedLinear(self.heads * self.v_dim, config.hidden_size)
        self.attn_sink = nn.Parameter(torch.empty(self.heads, dtype=torch.float32))
        self.vha_u = nn.Parameter(torch.empty(self.heads, self.heads // 4, dtype=dtype))
        self.vha_v = nn.Parameter(torch.empty(self.heads, self.heads // 4, dtype=dtype))
        self.indexer = ErnieIndexer(config, dtype)
        self.scale = (self.nope_dim + self.rope_width) ** -0.5

    def _select(self, query, weights, positions, state):
        keys = state.index_keys
        selected = []
        candidate_end = positions - self.window
        available = candidate_end + 1
        for index in range(query.shape[0]):
            count = int(available[index].item())
            if count <= 0:
                picks = torch.empty(0, dtype=torch.long, device=keys.device)
            else:
                scores = (query[index].float() @ keys[:count].float().T).relu()
                scores = (scores * weights[index].unsqueeze(-1)).sum(dim=0)
                order = torch.sort(scores, descending=True, stable=True).indices
                picks = order[: min(self.topk, count)]
            local_start = max(0, int(positions[index].item()) - self.window + 1)
            local_end = int(positions[index].item()) + 1
            local = torch.arange(local_start, local_end, dtype=torch.long, device=keys.device)
            selected.append(torch.cat((picks.to(torch.long), local)))
        return selected

    def forward(self, hidden, positions, state):
        residual = self.q_norm(self.wq_a(hidden))
        q_full = self.wq_b(residual).reshape(hidden.shape[0], self.heads, self.nope_dim + self.rope_width)
        q_nope = q_full[..., : self.nope_dim]
        q_rope = q_full[..., self.nope_dim :]
        cos, sin = self.rope(positions)
        q_rope = interleaved_rotate(q_rope, cos, sin, self.rope_width)

        kv_full = self.wkv_a(hidden)
        latent = self.kv_norm(kv_full[..., : self.kv_dim])
        k_pe = interleaved_rotate(kv_full[..., self.kv_dim :], cos, sin, self.rope.width)

        index_query, index_weights = self.indexer(hidden, residual, positions, state)
        state.latent = latent if state.latent is None else torch.cat((state.latent, latent), dim=0)
        state.k_pe = k_pe if state.k_pe is None else torch.cat((state.k_pe, k_pe), dim=0)
        state.length = state.latent.shape[0]
        selected = self._select(index_query, index_weights, positions, state)

        sinks = self.attn_sink.float()
        head_outputs = []
        for head in range(self.heads):
            start = head * (self.nope_dim + self.v_dim)
            rows = self.wkv_b.decode_rows(start, self.nope_dim + self.v_dim, torch.float32)
            wk = rows[: self.nope_dim]
            wv = rows[self.nope_dim :]
            q_abs = torch.einsum("td,dk->tk", q_nope[:, head, :].float(), wk)
            outputs = []
            for index, picks in enumerate(selected):
                latent_selected = state.latent[picks].float()
                k_pe_selected = state.k_pe[picks].float()
                scores = q_abs[index] @ latent_selected.T
                scores = scores + q_rope[index, head].float() @ k_pe_selected.T
                scores = scores * self.scale
                probs = torch.cat((scores, sinks[head].expand(1)), dim=-1).softmax(dim=-1)[..., :-1]
                outputs.append(wv @ (probs @ latent_selected))
            head_outputs.append(torch.stack(outputs, dim=0))
        attended = torch.stack(head_outputs, dim=1).to(hidden.dtype)
        mixed = vha_mix(attended, self.vha_u, self.vha_v)
        gate = torch.sigmoid(self.gate(residual).float()).to(mixed.dtype)
        return self.wo_b(mixed.reshape(hidden.shape[0], -1) * gate)


class ErnieDraftAttention(ErnieHcaAttention):
    def __init__(self, config, dtype):
        super().__init__(config, dtype, compressor=False, theta=config.rope_theta)

    def context_kv(self, hidden, positions):
        cos, sin = self.rope(positions)
        kv = self.kv_norm(self.wkv(hidden))
        return interleaved_rotate(kv, cos, sin, self.rope_width)

    def forward_block(self, hidden, positions, context):
        cos, sin = self.rope(positions)
        residual = self.q_norm(self.wq_a(hidden))
        query = self.wq_b(residual).reshape(hidden.shape[0], self.heads, self.head_dim)
        query = query.float() * torch.rsqrt(query.float().square().mean(dim=-1, keepdim=True) + self.eps)
        query = query.to(hidden.dtype)
        query = interleaved_rotate(query, cos, sin, self.rope_width)
        gate = self.gate(residual)
        kv = self.context_kv(hidden, positions)
        if context is None or context.numel() == 0:
            bank = kv
        else:
            bank = torch.cat((context[-self.window :], kv), dim=0)
        return self._bank_output(hidden, query, gate, bank, cos, sin), kv

    def _bank_output(self, hidden, query, gate, bank, cos, sin):
        scores = torch.einsum("thd,kd->thk", query.float(), bank.float()) * (self.head_dim ** -0.5)
        sink = self.attn_sink.float().expand(scores.shape[0], -1).unsqueeze(-1)
        probs = torch.cat((scores, sink), dim=-1).softmax(dim=-1)[..., :-1]
        attended = torch.einsum("thk,kd->thd", probs, bank.float()).to(query.dtype)
        mixed = vha_mix(attended, self.vha_u, self.vha_v)
        mixed = interleaved_rotate(mixed, cos, sin, self.rope_width, inverse=True)
        grouped = mixed.reshape(mixed.shape[0], self.groups, -1)
        projected = self.wo_a(grouped)
        projected = projected * torch.sigmoid(gate.float()).to(projected.dtype)
        return self.wo_b(projected)
