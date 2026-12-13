# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed PhiMoE and GRIN-MoE causal decoders with sequential SparseMixer routing."""

import pcre
import torch
from torch import nn
from torch.nn import functional as F

from .attention import eager_gqa
from .checkpoint import rename_checkpoint_keys
from .llama import _W1W3W2MLP, _Attention, _Layer, _StandaloneDecoder
from .mixtral import SparseExpertMLP, normalize_expert_index
from .phi_config import grinmoe_config, phimoe_config
from .phimoe_ops import longrope_tables, sparsemixer


class _SparseMixerExperts(SparseExpertMLP):
    router_name = "router"

    def __init__(self, config, group):
        super().__init__(config, group)
        self.jitter = config["router_jitter_noise"]
        if config["hidden_act"] == "gelu":
            for expert in self.experts:
                expert.activation = F.gelu

    def route(self, logits):
        return sparsemixer(logits, self.jitter, False, self.top_k)


class _SparseMixerAttention(_Attention):
    def attend(self, q, k, v, mask):
        # SparseMixer makes discrete decisions at the jitter cutoff. Match
        # the native eager oracle's FP16 attention rounding before routing.
        if mask is None and q.size(-2) > 1:
            mask = torch.ones(q.size(-2), k.size(-2), dtype=torch.bool, device=q.device).tril()
        if mask is not None and mask.dtype == torch.bool:
            mask = torch.zeros_like(mask, dtype=q.dtype).masked_fill(~mask, torch.finfo(q.dtype).min)
        context, _ = eager_gqa(q, k, v, mask, self.head_dim**-0.5, self.repeats, 0.0, False)
        return context.transpose(1, 2)


class _SparseMixerLayer(_Layer):
    attention_class = _SparseMixerAttention
    norm_class = nn.LayerNorm
    mlp_class = _SparseMixerExperts


class StandalonePhimoe(_StandaloneDecoder):
    family = "phimoe"
    layer_class = _SparseMixerLayer
    norm_class = nn.LayerNorm

    def __init__(self, config):
        settings, checkpoint, self.longrope = phimoe_config(config)
        super().__init__(settings)
        self.config = checkpoint
        if self.config["lm_head_bias"]:
            self.lm_head.bias = nn.Parameter(self.lm_head.weight.new_zeros(self.config["vocab"]))

    def rotary_embeddings(self, position_ids, dtype):
        return self.rotary_embeddings_for_step(position_ids, dtype, None)

    def rotary_embeddings_for_step(self, position_ids, dtype, cache):
        if not self.longrope:
            return super().rotary_embeddings(position_ids, dtype)
        powers = torch.arange(0, self.head_dim, 2, device=position_ids.device).float() / self.head_dim
        factors = torch.tensor(self.longrope.short_factor, dtype=torch.float32, device=position_ids.device)
        inverse = 1.0 / (factors * self.rope["theta"] ** powers)
        cos, sin = longrope_tables(
            position_ids,
            inverse,
            dtype,
            self.longrope.original_length,
            self.longrope.short_scale,
            self.longrope.long_scale,
            independent_rows=getattr(cache, "is_paged_dispatch_cache", False),
        )
        return cos.unsqueeze(1), sin.unsqueeze(1)

    def continuous_dispatch(self, **kwargs):
        dispatch = super().continuous_dispatch(**kwargs)
        if self.longrope:
            dispatch.full_prefill = True
        return dispatch

    def normalize_checkpoint_index(self, index):
        return normalize_expert_index(
            index,
            self.config["local_experts"],
            self.config["hidden_size"],
            self.config["intermediate_size"],
            "Phimoe",
        )


class _GrinMoeMLP(_W1W3W2MLP):
    gate_name = "gate"
    up_name = "up"
    down_name = "down"


def _grinmoe_checkpoint_name(name):
    return pcre.sub(
        r"(\.block_sparse_moe\.experts\.\d+)\.w([123])\.",
        lambda match: f"{match[1]}.{('gate', 'down', 'up')[int(match[2]) - 1]}.",
        name,
    )


class _GrinMoeExperts(_SparseMixerExperts):
    router_name = "gate"
    expert_class = _GrinMoeMLP


class _GrinMoeLayer(_SparseMixerLayer):
    mlp_name = "block_sparse_moe"
    mlp_class = _GrinMoeExperts


class StandaloneGrinMoe(_StandaloneDecoder):
    family = "grinmoe"
    layer_class = _GrinMoeLayer
    norm_class = nn.LayerNorm

    def __init__(self, config):
        settings, config = grinmoe_config(config)
        super().__init__(settings)
        self.config = config
        if self.config["lm_head_bias"]:
            self.lm_head.bias = nn.Parameter(self.lm_head.weight.new_zeros(self.config["vocab"]))

    def project_logits(self, hidden):
        return super().project_logits(hidden).float()

    def normalize_checkpoint_index(self, index):
        return rename_checkpoint_keys(index, _grinmoe_checkpoint_name, "GRIN-MoE")
