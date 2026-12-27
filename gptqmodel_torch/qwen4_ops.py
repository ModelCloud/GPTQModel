# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import math

import torch
from torch import nn

from .nn import rotate_half
from .qwen_delta import GatedDeltaNet, GatedRMSNorm, OffsetRMSNorm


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
    def __init__(self, config, layer_idx, **kwargs):
        super().__init__(config, layer_idx, **kwargs)
        self.norm = Qwen4ExpTextRMSNormGated(
            self.delta_net.value_head_dim, config.rms_norm_eps, config.output_gate_type
        )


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


class Qwen4Indexer(nn.Module):
    """Score complete groups of valid tokens and admit each query's partial group."""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        indexer = config.indexer
        self.head_dim = indexer.head_dim
        self.group_size = indexer.compress_ratio
        self.group_budget = indexer.group_budget
        self.index_qk_proj = nn.Linear(config.hidden_size, (indexer.heads + 1) * self.head_dim, bias=False)
        self.q_norm = Qwen4ExpTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen4ExpTextRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def _row_mask(self, queries, history, valid, packed_bounds, centers=None):
        query_length = queries.shape[0]
        mask = torch.zeros((query_length, valid.numel()), dtype=torch.bool, device=valid.device)
        if packed_bounds is not None:
            for start, end in zip(packed_bounds, packed_bounds[1:]):
                mask[start:end, start:end] = self._row_mask(
                    queries[start:end],
                    history[start:end],
                    valid[start:end],
                    None,
                )
            return mask
        physical_positions = valid.nonzero(as_tuple=True)[0]
        query_has_token = valid[-query_length:]
        query_ranks = valid.long().cumsum(0)[-query_length:]
        completed = query_ranks // self.group_size
        group_count = physical_positions.numel() // self.group_size
        offsets = torch.arange(self.group_size, device=valid.device)
        if group_count and self.group_budget:
            # Pool before normalization and apply the rotary phase of each group's first token.
            members = physical_positions[: group_count * self.group_size].view(group_count, self.group_size)
            if centers is None:
                keys = history[members, : self.head_dim].float().mean(dim=1).to(history.dtype)
                phase = history[members[:, 0], self.head_dim :]
                cos, sin = phase.chunk(2, dim=-1)
                centers = apply_rotary_pos_emb(self.k_norm(keys).unsqueeze(1), cos=cos, sin=sin).squeeze(1)
            else:
                centers = centers[:group_count]
            scores = (queries.float() @ centers.float().T).relu().sum(dim=1) / math.sqrt(self.head_dim)
            # The reference ranks a uniform number of candidate slots. Retain
            # those masked slots so tied scores use the same top-k ordering.
            capacity = (valid.numel() + self.group_size - 1) // self.group_size
            scores = nn.functional.pad(scores, (0, capacity - group_count), value=-torch.inf)
            group_ids = torch.arange(capacity, device=valid.device)
            scores = scores.masked_fill(group_ids >= completed[:, None], -torch.inf)
            chosen = scores.topk(min(capacity, self.group_budget), dim=-1).indices
            selected_positions = members[chosen.clamp_max(group_count - 1)].flatten(1)
            present = (chosen < completed[:, None]).repeat_interleave(self.group_size, dim=1)
            rows, columns = (present & query_has_token[:, None]).nonzero(as_tuple=True)
            mask[rows, selected_positions[rows, columns]] = True
        tail_ranks = completed[:, None] * self.group_size + offsets[:-1]
        rows, columns = ((tail_ranks < query_ranks[:, None]) & query_has_token[:, None]).nonzero(as_tuple=True)
        mask[rows, physical_positions[tail_ranks[rows, columns]]] = True
        return mask

    def forward(self, hidden_states, phases, compression_mask, cache=None, packed_bounds=None):
        projected = self.index_qk_proj(hidden_states).unflatten(-1, (-1, self.head_dim))
        query, key = projected[..., :-1, :], projected[..., -1, :]
        cos, sin = (phase.expand(hidden_states.shape[0], -1, -1) for phase in phases)
        queries = apply_rotary_pos_emb(self.q_norm(query), cos=cos, sin=sin, unsqueeze_dim=2)
        history = torch.cat((key, cos, sin), dim=-1)
        if cache is not None:
            length = history.size(1)
            size = self.group_size
            counts = nn.functional.pad(compression_mask.long().cumsum(1), (1, 0))
            tail = cache.get_compression_tail(self.layer_idx)
            capacity = (length + size - 1) // size
            width = history.size(-1)
            prefix = (
                torch.zeros(history.size(0), dtype=torch.long, device=history.device)
                if tail is None
                else counts[:, -length - 1] % size
            )
            # Each row contributes at most ``size - 1`` tail tokens plus
            # ``length`` current tokens. Keep one extra slot so invalid entries
            # scatter to a discarded position without branching on device
            # values, avoiding a per-row host synchronization.
            sequence_length = size - 1 + length
            sequence = history.new_zeros(history.size(0), sequence_length + 1, width)
            if tail is not None:
                tail_offsets = torch.arange(size, device=history.device)
                tail_positions = tail_offsets.unsqueeze(0).expand(history.size(0), size)
                tail_positions = torch.where(
                    tail_positions < prefix[:, None],
                    tail_positions,
                    torch.full_like(tail_positions, sequence_length),
                )
                # Match the old group assignment's cast when autocast changed
                # the stored projection dtype during prefill.
                sequence.scatter_(
                    1,
                    tail_positions.unsqueeze(-1).expand(-1, -1, width),
                    tail.to(dtype=history.dtype),
                )
            current_mask = compression_mask[:, -length:].bool()
            current_ranks = current_mask.long().cumsum(1) - 1
            current_positions = prefix[:, None] + current_ranks
            current_positions = torch.where(
                current_mask,
                current_positions,
                torch.full_like(current_positions, sequence_length),
            )
            sequence.scatter_(
                1,
                current_positions.unsqueeze(-1).expand(-1, -1, width),
                history,
            )
            sequence = sequence[:, :sequence_length]
            groups = sequence[:, : capacity * size].reshape(
                history.size(0), capacity, size, width
            )
            token_counts = prefix + counts[:, -1] - counts[:, -length - 1]
            complete = torch.div(token_counts, size, rounding_mode="floor")
            leftover = token_counts - complete * size
            offsets = torch.arange(size, device=history.device)
            next_tail_positions = (complete * size)[:, None] + offsets[None, :]
            next_tail_valid = offsets[None, :] < leftover[:, None]
            next_tail_positions = next_tail_positions.clamp(max=sequence_length - 1)
            next_tail = torch.gather(
                sequence,
                1,
                next_tail_positions.unsqueeze(-1).expand(-1, -1, width),
            )
            next_tail = next_tail.masked_fill(~next_tail_valid.unsqueeze(-1), 0)
            means = groups[..., : self.head_dim].float().mean(2).to(history.dtype)
            pooled_cos, pooled_sin = groups[:, :, 0, self.head_dim :].chunk(2, -1)
            centers = apply_rotary_pos_emb(self.k_norm(means)[:, None], cos=pooled_cos, sin=pooled_sin).squeeze(1)
            centers = cache.update_compressed_states(
                centers, self.layer_idx, counts, length, group_size=size, tail=next_tail, groups=groups
            )
            return torch.stack(
                [self._row_mask(q, None, valid, None, k) for q, k, valid in zip(queries, centers, compression_mask)]
            )[:, None]
        return torch.stack(
            [
                self._row_mask(query_row, key_row, valid, packed_bounds)
                for query_row, key_row, valid in zip(queries, history, compression_mask)
            ]
        )[:, None]
