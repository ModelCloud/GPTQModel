# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Original Inkling text attention, convolution state, and sparse experts."""

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .attention import eager_gqa
from .hybrid_decoder import HybridDecoder, _HybridCache
from .inkling_checkpoint import inkling_head_width, normalize_inkling_index
from .inkling_ops import InklingRelativeLogits, InklingRouter, InklingSharedProjection, InklingShortResidual
from .llama import _MLP, _Attention, _Layer, _positive_float, _positive_int, _RMSNorm, packed_linear
from .llama_layers import GatedMLP
from .mixtral import apply_experts


def _layer_schedule(config, name, count, default, choices):
    values = config.get(name)
    values = default if values is None else values
    if not isinstance(values, (list, tuple)) or len(values) != count or any(value not in choices for value in values):
        raise ValueError(f"Invalid Inkling {name}")
    return list(values)


def inkling_text_config(config):
    if config.get("model_type") != "inkling_text":
        raise ValueError("Expected model_type='inkling_text'")
    cfg = {
        "hidden_size": 6144, "num_hidden_layers": 66, "vocab_size": 201024,
        "num_attention_heads": 64, "num_key_value_heads": 8, "head_dim": 128,
        "swa_num_attention_heads": 64, "swa_num_key_value_heads": 16, "swa_head_dim": 128,
        "d_rel": 16, "rel_extent": 1024, "log_scaling_n_floor": None, "log_scaling_alpha": 0.1,
        "intermediate_size": 24576, "moe_intermediate_size": 3072, "hidden_act": "silu",
        "n_routed_experts": 256, "n_shared_experts": 2, "num_experts_per_tok": 6, "shared_expert_sink": True,
        "route_scale": 8., "logits_mup_width_multiplier": 24., "rms_norm_eps": 1e-6, "tie_word_embeddings": False,
    }
    cfg.update(config)
    cfg["conv_kernel_size"] = _positive_int(config.get("conv_kernel_size", config.get("sconv_kernel_size", 4)), "conv_kernel_size")
    cfg["sliding_window"] = _positive_int(config.get("sliding_window_size", config.get("sliding_window", 512)), "sliding_window_size")
    if config.get("dense_intermediate_size") is not None:
        cfg["moe_intermediate_size"] = cfg["intermediate_size"]
        cfg["intermediate_size"] = config["dense_intermediate_size"]
    count = _positive_int(cfg["num_hidden_layers"], "num_hidden_layers")
    local = config.get("local_layer_ids")
    if local is not None and (not isinstance(local, (list, tuple)) or any(type(i) is not int or not 0 <= i < count for i in local)):
        raise ValueError("Invalid Inkling local_layer_ids")
    local = set(local) if local is not None else {i for i in range(count) if (i + 1) % 6}
    cfg["layer_types"] = _layer_schedule(
        cfg, "layer_types", count, ["hybrid_sliding" if i in local else "hybrid" for i in range(count)],
        ("hybrid_sliding", "hybrid"),
    )
    dense = config.get("dense_mlp_idx", 0)
    if type(dense) is not int or not 0 <= dense <= count:
        raise ValueError("Invalid Inkling dense_mlp_idx")
    cfg["mlp_layer_types"] = _layer_schedule(
        cfg, "mlp_layer_types", count, ["dense"] * dense + ["sparse"] * (count - dense), ("dense", "sparse"),
    )
    for field in ("swa_num_attention_heads", "swa_num_key_value_heads", "swa_head_dim", "d_rel", "rel_extent",
                  "n_routed_experts", "num_experts_per_tok", "moe_intermediate_size"):
        _positive_int(cfg[field], field)
    if cfg["swa_num_attention_heads"] % cfg["swa_num_key_value_heads"]:
        raise ValueError("Inkling sliding attention heads must be divisible by its KV head count")
    if type(cfg["n_shared_experts"]) is not int or cfg["n_shared_experts"] < 0 or cfg["num_experts_per_tok"] > cfg["n_routed_experts"]:
        raise ValueError("Invalid Inkling expert counts")
    if cfg["hidden_act"] not in ("silu", "gelu", "gelu_pytorch_tanh") or any(
        config.get(name) for name in ("q_bias", "o_bias", "attention_bias", "mlp_bias", "final_logit_softcapping")
    ) or config.get("use_sconv") is False:
        raise ValueError("Unsupported Inkling text geometry")
    if cfg["log_scaling_n_floor"] is not None:
        _positive_int(cfg["log_scaling_n_floor"], "log_scaling_n_floor")
    _positive_float(cfg["route_scale"], "route_scale")
    _positive_float(cfg["logits_mup_width_multiplier"], "logits_mup_width_multiplier")
    limit = cfg.get("unpadded_vocab_size")
    if limit is not None and (type(limit) is not int or not 0 < limit <= cfg["vocab_size"]):
        raise ValueError("Invalid Inkling unpadded_vocab_size")
    return cfg


class _InklingCache(_HybridCache):
    def update_conv_state(self, signal, layer_idx, state_idx=0, *, conv_kernel_size):
        return super().update_conv_state(signal, (layer_idx, state_idx), conv_kernel_size=conv_kernel_size)


class _InklingAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        sliding = config["layer_types"][index] == "hybrid_sliding"
        if sliding:
            heads, kv_heads, head_dim = (config[f"swa_{name}"] for name in ("num_attention_heads", "num_key_value_heads", "head_dim"))
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.per_head_qk_norm = True
        self._init_qk_norms(head_dim, config["rms_norm_eps"])
        self.scale = 1 / head_dim
        self.log_floor = None if sliding else config["log_scaling_n_floor"]
        self.log_alpha = config["log_scaling_alpha"]
        extent = min(config["rel_extent"], config["sliding_window"]) if sliding else config["rel_extent"]
        self.r_proj = packed_linear(config, config["hidden_size"], heads * config["d_rel"], group, False)
        self.rel_logits_proj = InklingRelativeLogits(config["d_rel"], extent)
        channels = kv_heads * head_dim
        self.k_sconv = InklingShortResidual(channels, config["conv_kernel_size"], index, 0)
        self.v_sconv = InklingShortResidual(channels, config["conv_kernel_size"], index, 1)

    def forward(self, x, rotations, mask, cache, *, cache_slot=None, padding=None):
        positions = rotations
        q, k, v = self.project_qkv(x)
        q, k, v = self.reshape_qkv_heads(
            q, self.k_sconv(k, padding, cache, layer=cache_slot), self.v_sconv(v, padding, cache, layer=cache_slot),
        )
        k, v = self.cached_kv(cache, k, v, None, cache_slot)
        keys = torch.arange(k.size(-2), device=x.device) + positions[-1] + 1 - k.size(-2)
        distance = positions[:, None] - keys
        relative = self.r_proj(x).unflatten(-1, (q.size(1), -1))
        bias = self.rel_logits_proj(relative, distance)
        if self.log_floor:
            factor = (1 + self.log_alpha * ((positions + 1) / self.log_floor).clamp_min(1).log()).to(q.dtype)
            factor = factor[None, None, :, None]
            q, bias = q * factor, bias * factor
        if mask is None or mask.dtype == torch.bool:
            valid = distance >= 0 if mask is None else mask
            bias = bias.masked_fill(~valid, torch.finfo(bias.dtype).min)
        else:
            bias = bias + mask
        context, _ = eager_gqa(q, k, v, bias, self.scale, self.repeats, 0., False)
        return self.project_output(context.flatten(2))


class _InklingMLP(_MLP):
    def __init__(self, config, group):
        super().__init__(config, group)
        self.act_fn = ACT2FN[config["hidden_act"]]

    def forward(self, x, activation=None, *, post_activation_limit=None):
        return GatedMLP.forward(
            self, x, self.act_fn if activation is None else activation, post_activation_limit=post_activation_limit,
        )


class _DenseMLP(_InklingMLP):
    def __init__(self, config, group):
        super().__init__(config, group)
        self.global_scale = nn.Parameter(torch.ones(1))

    def forward(self, x, activation=None, *, post_activation_limit=None):
        return super().forward(x, activation, post_activation_limit=post_activation_limit) * self.global_scale


class _RoutedMLP(nn.Module):
    def __init__(self, config, group):
        super().__init__()
        count, shared = config["n_routed_experts"], config["n_shared_experts"]
        width, inner = config["hidden_size"], config["moe_intermediate_size"]
        self.gate = InklingRouter(
            width, count, shared if config["shared_expert_sink"] else 0,
            config["num_experts_per_tok"], config["route_scale"],
        )
        expert = dict(config, intermediate_size=inner)
        self.experts = nn.ModuleList(_InklingMLP(expert, group) for _ in range(count))
        self.shared_experts = InklingSharedProjection(shared, width, inner, config["hidden_act"]) if shared else None

    def forward(self, hidden):
        tokens = hidden.flatten(0, 1)
        _, weights, ids, shared = self.gate(tokens)
        routed = apply_experts(tokens, self.experts, ids, weights)
        if self.shared_experts is not None:
            routed = routed + self.shared_experts(tokens, shared)
        return routed.reshape_as(hidden)


class _InklingLayer(_Layer):
    attention_class = _InklingAttention

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        mlp = _DenseMLP if config["mlp_layer_types"][index] == "dense" else _RoutedMLP
        super().__init__(config, index, heads, kv_heads, head_dim, group, mlp_class=mlp)
        self.attn_sconv = InklingShortResidual(config["hidden_size"], config["conv_kernel_size"], index, 2)
        self.mlp_sconv = InklingShortResidual(config["hidden_size"], config["conv_kernel_size"], index, 3)

    def forward(self, x, rotations, mask, cache, *, padding=None, cache_slot=None):
        attended = self.self_attn(
            self.input_layernorm(x), rotations, mask, cache, padding=padding, cache_slot=cache_slot,
        )
        x = x + self.attn_sconv(attended, padding, cache, layer=cache_slot)
        return x + self.mlp_sconv(self.mlp(self.post_attention_layernorm(x)), padding, cache, layer=cache_slot)


class _NormedEmbedding(nn.Embedding):
    def __init__(self, config):
        super().__init__(config["vocab_size"], config["hidden_size"], padding_idx=config.get("pad_token_id"))
        self.embed_norm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])

    def forward(self, ids):
        return self.embed_norm(super().forward(ids))


class StandaloneInklingText(HybridDecoder):
    family = "inkling_text"
    final_norm_name = "norm"
    cache_class = _InklingCache
    layer_class = _InklingLayer
    auxiliary_tensor_prefixes = ("model.mtp.", "mtp.")

    def __init__(self, config, *, head_width=None):
        super().__init__(inkling_text_config(config))
        config = self.config
        self.visible_vocab = config.get("unpadded_vocab_size") or config["vocab_size"]
        self.model.embed_tokens = _NormedEmbedding(config)
        self.lm_head = nn.Linear(config["hidden_size"], head_width or self.visible_vocab, bias=False)
        self.tie_weights()
        self.keep_in_fp32 = {
            f"model.layers.{i}.mlp.gate.global_scale" for i, kind in enumerate(config["mlp_layer_types"]) if kind == "sparse"
        } | {"e_score_correction_bias"}

    @classmethod
    def from_dense_index(cls, config, index):
        return cls(config, head_width=inkling_head_width(config, index))

    from_packed_index = from_dense_index

    def normalize_checkpoint_index(self, index):
        return normalize_inkling_index(index, self.config, backbone="model")

    def rotary_embeddings(self, position_ids, dtype):
        return position_ids[0]

    def rotary_embeddings_for_step(self, position_ids, dtype, cache):
        offset = cache.get_seq_length() if cache is not None else 0
        return torch.arange(position_ids.size(-1), device=position_ids.device) + offset

    def run_layer(self, layer, x, context, mask, recurrent_mask, cache):
        return layer(x, context, mask, cache, padding=recurrent_mask)

    def project_logits(self, hidden):
        return F.linear(hidden / self.config["logits_mup_width_multiplier"], self.lm_head.weight[:self.visible_vocab])
