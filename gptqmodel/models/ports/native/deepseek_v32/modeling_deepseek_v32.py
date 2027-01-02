# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V32 latent-attention decoder."""

import torch
from torch import nn

from gptqmodel_torch.execution_traits import TOKEN_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import OutputRecorder, create_compression_mask
from ..deepseek_v3 import modeling_deepseek_v3 as mla
from .configuration_deepseek_v32 import DeepseekV32Config


class DeepseekV32RMSNorm(mla.DeepseekV3RMSNorm):
    pass


class DeepseekV32RotaryEmbedding(mla.DeepseekV3RotaryEmbedding):
    pass


class DeepseekV32Indexer(nn.Module):
    rotate = staticmethod(mla.apply_rotary_pos_emb)

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.index_topk = config.index_topk
        projection = mla.typed_projection(config)
        self.qk_rope_head_dim = projection.rotary_dim
        self.wq_b = nn.Linear(projection.query_rank, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.hidden_size, self.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6)
        self.weights_proj = nn.Linear(config.hidden_size, self.n_heads, bias=False)

    def forward(self, hidden_states, q_resid, position_embeddings, attention_mask, cache=None, **kwargs):
        batch, length = hidden_states.shape[:2]
        q = self.wq_b(q_resid).reshape(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_norm(self.wk(hidden_states)).unsqueeze(1)
        split = [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim]
        qr, q0 = q.split(split, -1)
        kr, k0 = k.split(split, -1)
        qr, kr = self.rotate(qr, kr, *position_embeddings)
        q = torch.cat((qr, q0), -1)
        k = torch.cat((kr, k0), -1).squeeze(1)
        packed = attention_mask.ndim == 1
        attention_mask = torch.atleast_2d(attention_mask)
        counts = attention_mask[:, -(length + 1) :]
        increments = counts.diff(dim=1)
        valid = increments > 0
        if not packed:
            order = (~valid).long().argsort(dim=1, stable=True)
            k = k.masked_fill(~valid.unsqueeze(-1), 0).gather(1, order.unsqueeze(-1).expand_as(k))
            if cache is not None:
                k = cache.update_compressed_states(k, self.layer_idx, attention_mask, length)
        dot = q.float() @ k.float().transpose(1, 2).unsqueeze(1)
        weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype))
        scores = self.combine_scores(dot, weights)
        if packed:
            # Non-unit count jumps mark document boundaries; scores are already in physical token order.
            physical = torch.arange(length, device=k.device)
            starts = torch.where(increments > 1, physical, 0).cummax(dim=1).values
            allowed = (physical >= starts.unsqueeze(-1)) & (physical <= physical[:, None])
        else:
            ranks = attention_mask[:, 1:] - 1
            physical = torch.arange(ranks.shape[1], device=k.device)
            live = attention_mask.diff(dim=1) > 0
            scores = scores.gather(-1, ranks.clamp(0, k.shape[1] - 1)[:, None, :].expand(-1, length, -1))
            allowed = live[:, None, :] & valid.unsqueeze(-1) & (physical <= physical[-length:, None])
        scores = scores.masked_fill(~allowed, float("-inf"))
        values, index = scores.topk(min(self.index_topk, scores.shape[-1]), dim=-1)
        index = index.masked_fill(values.isneginf(), -1)
        return nn.functional.pad(index.int(), (0, self.index_topk - index.shape[-1]), value=-1)

    def combine_scores(self, dot, weights):
        return (dot.relu() * weights.transpose(1, 2).unsqueeze(-1)).sum(1)


def indexed_attn_mask(states, indices, capacity, implementation):
    batch, length, _ = indices.shape
    selected = states.new_zeros((batch, length, capacity + 1), dtype=torch.bool)
    selected.scatter_(-1, indices.long().masked_fill(indices < 0, capacity), True)
    allowed = selected[:, None, :, :capacity]
    if implementation == "sdpa":
        return allowed
    return states.new_zeros(allowed.shape).masked_fill(~allowed, torch.finfo(states.dtype).min)


class DeepseekV32Attn(mla.DeepseekV3Attn):
    norm_class = DeepseekV32RMSNorm
    has_indexer = True

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.indexer = DeepseekV32Indexer(config, layer_idx)

    def indexed_mask(self, states, latent, rotary, mask, cache):
        indices = self.indexer(states, latent, rotary, mask, cache=cache)
        capacity = states.size(1) if mask.ndim == 1 else mask.shape[-1] - 1
        return indexed_attn_mask(states, indices, capacity, self.config.resolved_attn)


class DeepseekV32TopkRouter(mla.DeepseekV3TopkRouter):
    pass


class DeepseekV32MLP(mla.DeepseekV3MLP):
    pass


class DeepseekV32Experts(mla.DeepseekV3Experts):
    pass


class DeepseekV32MoE(mla.DeepseekV3MoE):
    experts_class = DeepseekV32Experts
    router_class = DeepseekV32TopkRouter
    mlp_class = DeepseekV32MLP


class DeepseekV32DecoderLayer(mla.DeepseekV3DecoderLayer):
    attn_class = DeepseekV32Attn
    mlp_class = DeepseekV32MLP
    moe_class = DeepseekV32MoE
    norm_class = DeepseekV32RMSNorm


class DeepseekV32ModelBase(mla.DeepseekV3ModelBase):
    strict_fp32_patterns = ["e_score_correction_bias", "router.weight"]

    config_class = DeepseekV32Config
    no_split_modules = ["DeepseekV32DecoderLayer"]
    _can_record_outputs = {
        "hidden_states": DeepseekV32DecoderLayer,
        "attentions": DeepseekV32Attn,
        "router_logits": OutputRecorder(DeepseekV32TopkRouter, index=0),
    }


class DeepseekV32Model(DeepseekV32ModelBase, mla.DeepseekV3Model):
    @staticmethod
    def prepare_attn_mask(config, states, mask, cache, position_ids, *, cu_seq_lens_q=None):
        if cu_seq_lens_q is not None and cache is not None:
            raise ValueError("Packed token-level indexed attention requires use_cache=False.")
        return create_compression_mask(config, states, mask, cache, cu_seq_lens_q=cu_seq_lens_q)

    layer_class = DeepseekV32DecoderLayer
    rotary_class = DeepseekV32RotaryEmbedding
    norm_class = DeepseekV32RMSNorm


class DeepseekV32ForCausalLM(DeepseekV32ModelBase, mla.DeepseekV3ForCausalLM):
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT
    decoder_class = DeepseekV32Model
