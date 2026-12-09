# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Jamba with independently scheduled Mamba-v1, attention and routed feed-forward layers."""

from torch.nn import functional as F

from .hybrid_config import jamba_config
from .hybrid_decoder import HybridDecoder, SequentialHybridLayer
from .llama import _MLP, _Attention, _RMSNorm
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
        super().__init__(jamba_config(config))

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
