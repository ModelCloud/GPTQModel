# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Grouped gated-delta attention shared by GigaChat 3.5 and 4."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from gptqmodel_torch.qwen_delta import (
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)

from .runtime import Cache, TransformersKwargs, Unpack


if TYPE_CHECKING:
    from .gigachat4.configuration_gigachat4 import GigaChat4Config
    from .gigachat35.configuration_gigachat35 import GigaChat35Config


class GigaChatGatedDeltaNet(nn.Module):
    """Gated DeltaNet with GigaChat's packed projections and recurrent cache."""

    def __init__(
        self,
        config: GigaChat35Config | GigaChat4Config,
        layer_idx: int,
        *,
        norm_class: type[nn.Module],
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.key_heads = config.linear_num_key_heads
        self.value_heads = config.linear_num_value_heads
        self.key_head_dim = config.linear_key_head_dim
        self.value_head_dim = config.linear_value_head_dim
        self.key_width = self.key_head_dim * self.key_heads
        self.value_width = self.value_head_dim * self.value_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.conv_dim = self.key_width * 2 + self.value_width
        self.ratio = self.value_heads // self.key_heads
        self.gating_type = config.linear_gating_type
        self.sigmoid_gate_scale = config.linear_sigmoid_gate_scale

        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.in_proj_qkvz = nn.Linear(
            self.hidden_size, 2 * self.key_width + 2 * self.value_width, bias=False
        )
        self.in_proj_ba = nn.Linear(self.hidden_size, 2 * self.value_heads, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.value_heads))
        self.A_log = nn.Parameter(torch.empty(self.value_heads).uniform_(0, 16).log_())
        self.out = nn.Linear(self.value_width, self.hidden_size, bias=False)

        if self.gating_type == "gated_rmsnorm":
            self.norm = norm_class(
                self.value_head_dim,
                eps=config.linear_attn_o_norm_eps,
                activation="silu",
                zero_centered=False,
            )
        elif self.gating_type in (
            "gated_rmsnorm_sigmoid",
            "gated_rmsnorm_sigmoid_zero_centered",
        ):
            self.norm = norm_class(
                self.value_head_dim,
                eps=config.linear_attn_o_norm_eps,
                activation="sigmoid",
                zero_centered=self.gating_type == "gated_rmsnorm_sigmoid_zero_centered",
            )
        else:
            self.norm = None

    def _split(self, mixed_qkvz: torch.Tensor, mixed_ba: torch.Tensor):
        batch, seq = mixed_qkvz.shape[:2]
        qkvz = mixed_qkvz.view(
            batch,
            seq,
            self.key_heads,
            2 * self.key_head_dim + 2 * self.value_head_dim * self.ratio,
        )
        ba = mixed_ba.view(batch, seq, self.key_heads, 2 * self.ratio)
        query, key, value, z = qkvz.split(
            [
                self.key_head_dim,
                self.key_head_dim,
                self.value_head_dim * self.ratio,
                self.value_head_dim * self.ratio,
            ],
            dim=-1,
        )
        b, a = ba.split([self.ratio, self.ratio], dim=-1)
        value = value.reshape(batch, seq, self.value_heads, self.value_head_dim)
        z = z.reshape(batch, seq, self.value_heads, self.value_head_dim)
        b = b.reshape(batch, seq, self.value_heads)
        a = a.reshape(batch, seq, self.value_heads)
        return query, key, value, z, b, a

    def _conv(self, mixed: torch.Tensor, cache: Cache | None) -> torch.Tensor:
        context_length = mixed.shape[-1] + self.conv_kernel_size - 1
        if cache is not None:
            mixed = cache.update_conv_state(
                mixed, self.layer_idx, conv_kernel_size=self.conv_kernel_size
            )
            mixed = mixed[..., -context_length:]
        left_padding = context_length - mixed.shape[-1]
        if left_padding:
            mixed = F.pad(mixed, (left_padding, 0))
        return F.silu(self.conv1d(mixed))

    def _apply_output_gate(self, core_attn_out: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        batch, seq = core_attn_out.shape[:2]
        if self.gating_type == "gated_rmsnorm":
            output = self.norm(
                core_attn_out.reshape(-1, self.value_head_dim),
                z.reshape(-1, self.value_head_dim),
            )
        elif self.gating_type in (
            "gated_rmsnorm_sigmoid",
            "gated_rmsnorm_sigmoid_zero_centered",
        ):
            output = self.norm(
                core_attn_out.reshape(-1, self.value_head_dim),
                z.reshape(-1, self.value_head_dim),
            )
            if self.sigmoid_gate_scale != 1.0:
                output = output * self.sigmoid_gate_scale
        else:
            values = core_attn_out.reshape(batch, seq, -1)
            gate = z.reshape(batch, seq, -1) * self.sigmoid_gate_scale
            output = (values.to(torch.float32) * torch.sigmoid(gate.to(torch.float32))).to(
                values.dtype
            )
        return output.reshape(batch, seq, -1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Cache | None = None,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        if attention_mask is not None and attention_mask.ndim == 2:
            padding_mask = attention_mask[:, -hidden_states.shape[1] :, None].to(hidden_states)
            hidden_states = hidden_states * padding_mask
        batch, seq, _ = hidden_states.shape
        history = cache is not None and cache.has_previous_state(self.layer_idx)
        recurrent_state = cache.get_recurrent_state(self.layer_idx) if history else None

        qkvz = self.in_proj_qkvz(hidden_states)
        ba = self.in_proj_ba(hidden_states)
        query, key, value, z, b, a = self._split(qkvz, ba)
        mixed = torch.cat(
            (
                query.reshape(batch, seq, -1),
                key.reshape(batch, seq, -1),
                value.reshape(batch, seq, -1),
            ),
            dim=-1,
        ).transpose(1, 2)
        mixed = self._conv(mixed, cache).transpose(1, 2)

        query, key, value = mixed.split(
            [self.key_width, self.key_width, self.value_width], dim=-1
        )
        query = query.reshape(batch, seq, self.key_heads, self.key_head_dim)
        key = key.reshape(batch, seq, self.key_heads, self.key_head_dim)
        value = value.reshape(batch, seq, self.value_heads, self.value_head_dim)

        beta = b.sigmoid()
        g = -self.A_log.to(torch.float32).exp() * F.softplus(
            a.to(torch.float32) + self.dt_bias.to(torch.float32)
        )
        if self.ratio > 1:
            query = query.repeat_interleave(self.ratio, dim=2)
            key = key.repeat_interleave(self.ratio, dim=2)

        if history and seq == 1:
            core_attn_out, next_state = torch_recurrent_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=True,
            )
        else:
            core_attn_out, next_state = torch_chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=recurrent_state,
                output_final_state=cache is not None,
                use_qk_l2norm_in_kernel=True,
            )
        if cache is not None and next_state is not None:
            cache.update_recurrent_state(next_state, self.layer_idx)

        output = self._apply_output_gate(core_attn_out, z)
        return self.out(output)
