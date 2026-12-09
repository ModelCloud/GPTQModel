# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Xing4.0's multistream residual backbone on shared packed MLA."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .deepseek import StandaloneDeepseekV3, _DeepseekLayer, _LatentAttention, _RoutedMLP
from .deepseek_v4_ops import sinkhorn_balance
from .llama import _positive_float, _positive_int, _RMSNorm
from .nn import rms_norm


class _XingNorm(_RMSNorm):
    def forward(self, x):
        return (rms_norm(x.float(), self.eps) * self.weight).to(x.dtype)


class _XingAttention(_LatentAttention):
    norm_class = _XingNorm

    def rotate(self, tensor, rotations):
        return super().rotate(tensor.float(), rotations).to(tensor.dtype)


class _XingMoE(_RoutedMLP):
    wide_expert_sum = True


class _HyperConnection(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.streams = config["hc_mult"]
        self.steps = config["hc_sinkhorn_iters"]
        self.eps = config["hc_eps"]
        self.norm_eps = config.get("rms_norm_eps", 1e-6)
        self.bounds = config["mhc_h_res_clamp_min"], config["mhc_h_res_clamp_max"]
        self.groups = (self.streams, self.streams, self.streams**2)
        rows = sum(self.groups)
        self.hc_fn = nn.Parameter(torch.empty(rows, self.streams * config["hidden_size"]))
        self.hc_base = nn.Parameter(torch.zeros(rows))
        self.hc_scale = nn.Parameter(torch.ones(3))

    def forward(self, stream, branch, norm, *args):
        normalized = rms_norm(stream.flatten(-2).float(), self.norm_eps).to(stream.dtype)
        coefficients = F.linear(normalized, self.hc_fn).float()
        pre, post, logits = (
            (part * scale + offset) for part, scale, offset in zip(
                coefficients.split(self.groups, dim=-1),
                self.hc_scale.unbind(), self.hc_base.split(self.groups), strict=True,
            )
        )
        logits = logits.unflatten(-1, (self.streams, self.streams)).clamp(*self.bounds)
        mix = sinkhorn_balance((logits - logits.amax(-1, keepdim=True)).exp(), self.steps, self.eps)
        collapsed = (stream * pre.sigmoid().to(stream.dtype).unsqueeze(-1)).sum(-2)
        update = branch(norm(collapsed), *args).unsqueeze(-2)
        return (2 * post.sigmoid()).to(stream.dtype).unsqueeze(-1) * update + mix.to(stream.dtype) @ stream


class _XingLayer(_DeepseekLayer):
    attention_class = _XingAttention
    routed_mlp_class = _XingMoE
    norm_class = _XingNorm

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.attn_hc = _HyperConnection(config)
        self.ffn_hc = _HyperConnection(config)

    def forward(self, stream, rotations, mask, cache):
        stream = self.attn_hc(stream, self.self_attn, self.input_layernorm, rotations, mask, cache)
        return self.ffn_hc(stream, self.mlp, self.post_attention_layernorm)


class StandaloneXing4(StandaloneDeepseekV3):
    family = "xing4_0"
    layer_class = _XingLayer
    norm_class = _XingNorm
    keep_in_fp32 = ("e_score_correction_bias",)
    preserve_mtp = True

    def __init__(self, config):
        settings = {
            "vocab_size": 131072, "hidden_size": 3584, "intermediate_size": 9216, "num_hidden_layers": 40,
            "num_attention_heads": 32, "q_lora_rank": 1536, "moe_intermediate_size": 1024,
            "n_routed_experts": 64, "n_group": 8, "topk_group": 4, "num_experts_per_tok": 4,
            "first_k_dense_replace": 2, "routed_scaling_factor": 2.0,
            "hc_mult": 4, "hc_sinkhorn_iters": 20, "hc_eps": 1e-6,
            "mhc_h_res_clamp_min": -30, "mhc_h_res_clamp_max": 30,
            **config,
        }
        heads = _positive_int(settings["num_attention_heads"], "num_attention_heads")
        kv_heads = settings.get("num_key_value_heads")
        if kv_heads is not None and kv_heads != heads:
            raise ValueError("Xing4.0 requires one expanded KV head per query head")
        _positive_int(settings["hc_mult"], "hc_mult")
        _positive_int(settings["hc_sinkhorn_iters"], "hc_sinkhorn_iters")
        _positive_float(settings["hc_eps"], "hc_eps")
        lower, upper = settings["mhc_h_res_clamp_min"], settings["mhc_h_res_clamp_max"]
        if any(type(bound) not in (int, float) or not math.isfinite(bound) for bound in (lower, upper)) or lower > upper:
            raise ValueError("Invalid Xing4.0 residual mixing bounds")
        draft = settings.get("num_nextn_predict_layers", 0)
        depth = _positive_int(settings["num_hidden_layers"], "num_hidden_layers")
        dense = settings["first_k_dense_replace"]
        if type(draft) is not int or draft not in (0, 1):
            raise ValueError("Xing4.0 supports at most one stored draft block")
        if type(dense) is not int or not 0 <= dense <= depth:
            raise ValueError("Xing4.0 requires an in-range dense layer boundary")
        if settings.get("ep_size", 1) != 1 or settings.get("scoring_func", "sigmoid") != "sigmoid" or (
            settings.get("topk_method", "noaux_tc") != "noaux_tc"
        ):
            raise ValueError("Xing4.0 requires local experts with corrected sigmoid routing")
        self.auxiliary_tensor_prefixes = (f"model.layers.{depth}.",) if draft else ()
        super().__init__(settings)
        if self.rope["type"] not in ("default", "yarn"):
            raise ValueError("Xing4.0 requires fixed default or YaRN rotary frequencies")

    def prepare_embeddings(self, hidden):
        return hidden.unsqueeze(-2).expand(*hidden.shape[:-1], self.config["hc_mult"], hidden.size(-1)).contiguous()

    def rotary_embeddings(self, position_ids, dtype):
        return super().rotary_embeddings(position_ids, torch.float32)

    def run_layers(self, hidden, input_ids, rotations, masks, cache):
        streams = super().run_layers(hidden, input_ids, rotations, masks, cache)
        return streams.mean(-2)
