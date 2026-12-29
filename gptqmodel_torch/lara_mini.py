# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Lara Mini with Gated DeltaNet, local RoPE, and global NoPE."""

import torch
from torch import nn
from torch.nn import functional as F

from .checkpoint import CheckpointIndexView, rename_checkpoint_keys, split_checkpoint_rows
from .hybrid_config import lara_mini_config
from .hybrid_decoder import HybridDecoder
from .llama import _MLP, _Attention
from .mixtral import SparseExpertMLP, normalize_expert_index
from .olmo2 import _Olmo2Norm
from .qwen_delta import GatedDeltaNet
from .qwen_hybrid import packed_gated_delta


class _LaraGatedNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states, gate):
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        x = self.weight.float() * x
        x = x * F.silu(gate.float())
        return x.to(input_dtype)


class _LaraDeltaNet(GatedDeltaNet):
    gated_norm_class = _LaraGatedNorm


class _LaraAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.per_head_qk_norm = True
        eps = config["rms_norm_eps"]
        self.q_norm = _Olmo2Norm(head_dim, eps)
        self.k_norm = _Olmo2Norm(head_dim, eps)


class _LaraExperts(SparseExpertMLP):
    def __init__(self, config, group):
        super().__init__(config, group, renormalize=config["norm_topk_prob"])
        self.shared_expert = _MLP(dict(config, intermediate_size=config["shared_expert_intermediate_size"]), group)

    def router_logits(self, tokens):
        return F.linear(tokens.float(), self.router.weight.float())

    def forward(self, hidden):
        return super().forward(hidden) + self.shared_expert(hidden)


class _LaraLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.kind = config["layer_types"][index]
        if self.kind == "linear_attention":
            self.linear_attn = packed_gated_delta(config, index, group, delta=_LaraDeltaNet)
        else:
            self.self_attn = _LaraAttention(config, index, heads, kv_heads, head_dim, group)
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = _Olmo2Norm(width, eps)
        self.post_attn_layernorm = _Olmo2Norm(width, eps)
        self.mlp = _LaraExperts(config, group)

    def forward(self, hidden, rotations, mask, recurrent_mask, cache):
        normalized = self.input_layernorm(hidden)
        if self.kind == "linear_attention":
            padding = None if recurrent_mask is None else recurrent_mask.squeeze(-1)
            update = self.linear_attn(normalized, cache=cache, attention_mask=padding)
        else:
            positions = rotations if self.kind == "sliding_attention" else None
            update = self.self_attn(normalized, positions, mask, cache)
        hidden = hidden + update
        return hidden + self.mlp(self.post_attn_layernorm(hidden))


class StandaloneLaraMini(HybridDecoder):
    family = "lara_mini"
    layer_class = _LaraLayer
    final_norm_name = "norm"
    norm_class = _Olmo2Norm

    def __init__(self, config):
        super().__init__(lara_mini_config(config))
        self.keep_in_fp32 = {"A_log", "dt_bias"} | {f"model.layers.{i}.mlp.router.weight" for i in range(self.config["layers_hidden"])}

    def normalize_checkpoint_index(self, index):
        index = rename_checkpoint_keys(
            index, lambda name: name.replace(".linear_attn.out_norm.", ".linear_attn.norm."), "Lara Mini",
        )
        config = self.config
        index = normalize_expert_index(
            index, config["experts"], config["hidden_size"], config["moe_intermediate_size"], "Lara Mini",
        )
        refs = dict(index.refs)
        for layer, block in enumerate(self.model.layers):
            if block.kind != "linear_attention":
                continue
            mixer = block.linear_attn
            prefix = f"model.layers.{layer}.linear_attn.in_proj"
            geometry = mixer.delta_net
            sections = (("qkv", geometry.conv_dim), ("z", geometry.value_dim), ("b", geometry.value_heads), ("a", geometry.value_heads))
            names = tuple((f"{prefix}_{name}.weight", rows) for name, rows in sections)
            split_checkpoint_rows(refs, f"{prefix}.weight", names, (mixer.hidden_size,))
        return index if refs.keys() == index.refs.keys() else CheckpointIndexView(refs)
