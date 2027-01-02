# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Block-local and transient-global encoding over GPT-QModel's T5 runtime."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from gptqmodel_torch.attention import softcapped_eager_attn
from gptqmodel_torch.baichuan_layers import RMSNorm
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..runtime import OutputRecorder
from ..t5.modeling import T5Attn, T5Encoder, T5ForConditionalGeneration, T5Layer, T5Model, T5RelativeAttnBias
from .configuration import LongT5Config, LongT5EncoderConfig


_MASK_PENALTY = -1e10


@dataclass(frozen=True, slots=True)
class _EncoderAttnLayout:
    bias: torch.Tensor
    fully_masked: torch.Tensor
    token_mask: torch.Tensor
    last_global_slot: torch.Tensor | None


def _global_geometry(token_mask, block_size):
    positions = torch.arange(token_mask.size(1), device=token_mask.device)
    global_slots = positions[:token_mask.size(1) // block_size]
    # Only full blocks ending at a visible token count. Orphaned tokens join the last slot.
    last_slot = token_mask[:, block_size - 1::block_size].sum(dim=1) - 1
    token_slots = torch.minimum(positions // block_size, last_slot[:, None])
    return token_slots.masked_fill(~token_mask, -1), global_slots, last_slot


def _sum_global_slots(hidden, token_mask, last_slot, block_size):
    global_count = hidden.size(1) // block_size
    padding = -hidden.size(1) % block_size
    valid_hidden = hidden.masked_fill(~token_mask[..., None], 0)
    blocks = F.pad(valid_hidden, (0, 0, 0, padding)).unflatten(1, (-1, block_size))
    dtype = torch.float32 if hidden.dtype in (torch.float16, torch.bfloat16) else hidden.dtype
    totals = blocks.sum(dim=2, dtype=dtype)
    slots = torch.arange(totals.size(1), device=hidden.device)
    before_last = slots < last_slot[:, None]
    tail = totals.masked_fill(before_last[..., None], 0).sum(dim=1, keepdim=True)
    slots = slots[:global_count]
    full = totals[:, :global_count].masked_fill(~before_last[:, :global_count, None], 0)
    return (full + tail * (slots == last_slot[:, None])[..., None]).to(hidden.dtype)


class LongT5EncoderAttn(T5Attn):
    def __init__(self, config, layer_idx, *, relative=False):
        super().__init__(config, layer_idx, relative=relative)
        self.block_size = config.local_radius + 1
        self.global_block_size = config.global_block_size
        self.transient_global = config.encoder_attention_type == "transient-global"
        if self.transient_global:
            self.global_input_layernorm = RMSNorm(config.hidden_size, config.layer_norm_epsilon)
            self.global_relative_attn_bias = T5RelativeAttnBias(config) if relative else None

    def prepare_layout(self, token_mask, *, sdpa_dtype=None):
        block = self.block_size
        padding = -token_mask.size(1) % block
        query_mask = F.pad(token_mask, (0, padding)).unflatten(1, (-1, block))
        key_mask = F.pad(token_mask, (block, block + padding)).unfold(1, 3 * block, block)
        query_positions = torch.arange(block, device=token_mask.device)
        key_positions = torch.arange(-block, 2 * block, device=token_mask.device)
        within_radius = (query_positions[:, None] - key_positions).abs() < block
        visible = query_mask.unsqueeze(-1) & key_mask.unsqueeze(-2) & within_radius
        fully_masked = ~visible.any(dim=-1)
        local_bias = self.relative_attn_bias(query_positions, key_positions, consecutive=True)
        bias = local_bias.unsqueeze(1) + (~visible.unsqueeze(2)) * _MASK_PENALTY
        last_slot = None
        if self.transient_global:
            token_slots, global_slots, last_slot = _global_geometry(token_mask, self.global_block_size)
            distances = token_slots.unsqueeze(-1) - global_slots
            global_bias = self.global_relative_attn_bias.embed_distances(distances).permute(0, 3, 1, 2)
            global_visible = token_mask.unsqueeze(-1) == (global_slots <= last_slot[:, None]).unsqueeze(1)
            global_bias = global_bias + (~global_visible.unsqueeze(1)) * _MASK_PENALTY
            global_bias = F.pad(global_bias, (0, 0, 0, padding)).unflatten(2, (-1, block)).transpose(1, 2)
            bias = torch.cat((bias, global_bias), dim=-1)
            global_queries = F.pad(global_visible.any(dim=-1), (0, padding), value=global_slots.numel() > 0)
            fully_masked = fully_masked & ~global_queries.unflatten(1, (-1, block))
        if sdpa_dtype is not None:
            # cuDNN SDPA requires matching dtypes. Zero fully masked rows for the eager uniform-weight behavior.
            if sdpa_dtype == torch.float16:
                bias = bias.clamp_min(torch.finfo(sdpa_dtype).min)
            bias = bias.to(sdpa_dtype).masked_fill(fully_masked[:, :, None, :, None], 0)
        return _EncoderAttnLayout(bias, fully_masked, token_mask, last_slot)

    def forward(self, hidden_states, *, encoder_layout, attention_mask=None, relative_bias=None, cache=None, **kwargs):
        batch, length, _ = hidden_states.shape
        block = self.block_size
        padding = -length % block

        def split(projected):
            return projected.unflatten(-1, (self.attn_heads, self.head_dim)).transpose(1, 2)

        def windows(projected):
            padded = F.pad(split(projected), (0, 0, block, block + padding))
            return padded.unfold(2, 3 * block, block).transpose(-1, -2).transpose(1, 2)

        query = F.pad(split(self.q(hidden_states)), (0, 0, 0, padding))
        query = query.unflatten(2, (-1, block)).transpose(1, 2)
        key, value = windows(self.k(hidden_states)), windows(self.v(hidden_states))
        if self.transient_global and length >= self.global_block_size:
            summaries = _sum_global_slots(
                hidden_states, encoder_layout.token_mask.to(hidden_states.device),
                encoder_layout.last_global_slot.to(hidden_states.device), self.global_block_size,
            )
            summaries = self.global_input_layernorm(summaries)
            blocks = query.size(1)
            global_key = split(self.k(summaries)).unsqueeze(1).expand(-1, blocks, -1, -1, -1)
            global_value = split(self.v(summaries)).unsqueeze(1).expand(-1, blocks, -1, -1, -1)
            key = torch.cat((key, global_key), dim=-2)
            value = torch.cat((value, global_value), dim=-2)

        implementation = "eager" if kwargs.get("output_attentions") else self.config.resolved_attn
        bias = encoder_layout.bias.flatten(0, 1).to(query.device)
        if implementation == "sdpa":
            query = query.masked_fill(encoder_layout.fully_masked[:, :, None, :, None].to(query.device), 0)
            bias = bias.to(query.dtype)
        attend = softcapped_eager_attn if implementation == "eager" else self.config.attention_plan.kernel or softcapped_eager_attn
        context, weights = attend(
            self, query.flatten(0, 1), key.flatten(0, 1), value.flatten(0, 1), bias, scaling=1.0,
            dropout=self.config.dropout if self.training else 0.0, **kwargs,
        )
        context = context.reshape(batch, -1, self.attn_heads * self.head_dim)[:, :length]
        return self.out(context), None if weights is None else weights.unflatten(0, (batch, -1))


class LongT5EncoderLayer(T5Layer):
    _self_attn_class = LongT5EncoderAttn


class LongT5Encoder(T5Encoder):
    config_class = LongT5EncoderConfig
    _layer_class = LongT5EncoderLayer
    _can_record_outputs = {
        "hidden_states": LongT5EncoderLayer,
        "attentions": OutputRecorder(LongT5EncoderAttn, index=1, layer_name="self_attn"),
    }

    def _prepare_attn_mask(self, hidden, attention_mask):
        if hidden.size(1) == 0:
            raise ValueError("LongT5 requires at least one encoder token")
        first_attn = self.layers[0].self_attn
        device = first_attn.relative_attn_bias.weight.device
        token_mask = (
            torch.ones(hidden.shape[:2], dtype=torch.bool, device=device)
            if attention_mask is None else attention_mask.to(device=device, dtype=torch.bool)
        )
        if token_mask.shape != hidden.shape[:2]:
            raise ValueError("LongT5 encoder attention_mask must match the batch and token dimensions")
        return token_mask

    def run_layers(self, hidden, attention_mask, **kwargs):
        use_sdpa = self.config.resolved_attn == "sdpa" and not kwargs.get("output_attentions")
        dtype = hidden.dtype if use_sdpa else None
        layout = self.layers[0].self_attn.prepare_layout(attention_mask, sdpa_dtype=dtype)
        hidden = self.dropout(hidden)
        for layer in self.layers:
            hidden = layer(hidden, encoder_layout=layout, **kwargs)
        return self.dropout(self.norm(hidden))


class LongT5ForConditionalGeneration(T5ForConditionalGeneration):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    config_class = LongT5Config
    _encoder_class = LongT5Encoder
    no_split_modules = ["T5Layer", "LongT5EncoderLayer"]


class LongT5Model(T5Model):
    config_class = LongT5Config
    _encoder_class = LongT5Encoder
    no_split_modules = LongT5ForConditionalGeneration.no_split_modules
