# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Jamba with independently scheduled Mamba-v1, attention and routed feed-forward layers."""

from torch.nn import functional as F

from .hybrid_decoder import HybridDecoder, SequentialHybridLayer
from .llama import _MLP, _Attention, _positive_int, _RMSNorm
from .mamba import _Mixer
from .mixtral import SparseExpertMLP, normalize_expert_index


class _JambaMixer(_Mixer):
    def __init__(self, config, index, group):
        super().__init__(config, index, group)
        eps = config["rms_norm_eps"]
        self.dt_layernorm = _RMSNorm(self.rank, eps)
        self.b_layernorm = _RMSNorm(self.states, eps)
        self.c_layernorm = _RMSNorm(self.states, eps)

    def discretize(self, step, b, c):
        dt = F.softplus(self.dt_proj(self.dt_layernorm(step)).float())
        return dt, self.b_layernorm(b), self.c_layernorm(c)


class _Experts(SparseExpertMLP):
    router_name = "router"


class _Layer(SequentialHybridLayer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        size = config["hidden_size"]
        self.input_layernorm = _RMSNorm(size, config["rms_norm_eps"])
        self.pre_ff_layernorm = _RMSNorm(size, config["rms_norm_eps"])
        if index % config["attn_layer_period"] == config["attn_layer_offset"]:
            self.self_attn = _Attention(config, index, heads, kv_heads, head_dim, group)
        else:
            self.mamba = _JambaMixer(
                {
                    **config,
                    "intermediate_size": size * config["mamba_expand"],
                    "time_step_rank": config["mamba_dt_rank"],
                    "state_size": config["mamba_d_state"],
                    "conv_kernel": config["mamba_d_conv"],
                    "use_bias": config["mamba_proj_bias"],
                    "use_conv_bias": config["mamba_conv_bias"],
                },
                index,
                group,
            )
        if config["num_local_experts"] > 1 and index % config["expert_layer_period"] == config["expert_layer_offset"]:
            self.feed_forward = _Experts(config, group, renormalize=False, stable_routing=False)
        else:
            self.feed_forward = _MLP(config, group)


class StandaloneJamba(HybridDecoder):
    family = "jamba"
    layer_class = _Layer

    def __init__(self, config):
        cfg = {
            "attn_layer_offset": 4,
            "attn_layer_period": 8,
            "expert_layer_offset": 1,
            "expert_layer_period": 2,
            "num_experts": 16,
            "num_experts_per_tok": 2,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-6,
            "mamba_expand": 2,
            "mamba_d_state": 16,
            "mamba_d_conv": 4,
            "mamba_dt_rank": "auto",
            "mamba_proj_bias": False,
            "mamba_conv_bias": True,
            **config,
        }
        for name in ("attn", "expert"):
            period = _positive_int(cfg[name + "_layer_period"], name + "_layer_period")
            offset = cfg[name + "_layer_offset"]
            if type(offset) is not int or not 0 <= offset < period:
                raise ValueError(f"Invalid {name} layer offset")
        if cfg["mamba_dt_rank"] == "auto":
            cfg["mamba_dt_rank"] = (cfg["hidden_size"] + 15) // 16
        for key in (
            "mamba_expand",
            "mamba_d_state",
            "mamba_d_conv",
            "mamba_dt_rank",
            "num_experts",
            "num_experts_per_tok",
        ):
            _positive_int(cfg[key], key)
        cfg["num_local_experts"] = cfg["num_experts"]
        if cfg["num_experts_per_tok"] > cfg["num_experts"] or cfg.get("sliding_window") is not None:
            raise ValueError("Unsupported Jamba routing or sliding attention configuration")
        if cfg.get("attention_bias") or cfg.get("mlp_bias"):
            raise ValueError("Jamba requires bias-free attention and feed-forward projections")
        heads = _positive_int(cfg["num_attention_heads"], "num_attention_heads")
        if cfg.get("head_dim") not in (None, cfg["hidden_size"] // heads):
            raise ValueError("Jamba uses hidden_size // num_attention_heads for its attention head width")
        super().__init__(cfg)

    def rotary_embeddings(self, position_ids, dtype):
        return None

    def normalize_checkpoint_index(self, index):
        return normalize_expert_index(
            index,
            self.config["num_experts"],
            self.config["hidden_size"],
            self.config["intermediate_size"],
            "Jamba",
            module="feed_forward",
        )
