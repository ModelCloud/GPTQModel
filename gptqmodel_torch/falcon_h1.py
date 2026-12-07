# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Falcon-H1 parallel attention and recurrent decoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .llama import _MLP, _AppendCache, _Attention, _positive_int, _RMSNorm, _StandaloneDecoder
from .mamba import _StateCache
from .mamba2 import _Mixer
from .mamba2_ops import gated_rms_norm


class _HybridCache(_AppendCache, _StateCache):
    def __init__(self, windows):
        _AppendCache.__init__(self, windows)
        _StateCache.__init__(self)

    def get_seq_length(self, layer_idx=None):
        return _AppendCache.get_seq_length(self, layer_idx)


class _FalconAttention(_Attention):
    def position_qk(self, q, k, rotations):
        return super().position_qk(q, k * self.key_multiplier, rotations)


class _FalconMixer(_Mixer):
    def __init__(self, config, index, group):
        width = config.get("mamba_d_ssm", 1024)
        if width is None:
            width = config.get("mamba_expand", 2) * config["hidden_size"]
        heads = _positive_int(config.get("mamba_n_heads", 128), "mamba_n_heads")
        head_dim = config.get("mamba_d_head", "auto")
        super().__init__(
            {
                **config,
                "intermediate_size": width,
                "num_heads": heads,
                "head_dim": width // heads if head_dim == "auto" else head_dim,
                "n_groups": config.get("mamba_n_groups", 1),
                "state_size": config.get("mamba_d_state", 256),
                "chunk_size": config.get("mamba_chunk_size", 256),
                "conv_kernel": config.get("mamba_d_conv", 4),
                "time_step_limit": config.get("time_step_limit", (0.0, math.inf)),
                "layer_norm_epsilon": config["rms_norm_eps"],
                "use_bias": config.get("mamba_proj_bias", False),
                "out_proj_bias": config.get("projectors_bias", False),
                "use_conv_bias": config.get("mamba_conv_bias", True),
            },
            index,
            group,
        )
        self.factors = config.get("ssm_multipliers") or [1.0] * 5
        if len(self.factors) != 5:
            raise ValueError("Falcon-H1 requires five SSM multipliers")
        self.in_multiplier = config.get("ssm_in_multiplier", 1.0)
        self.before = config.get("mamba_norm_before_gate", True)
        if not config.get("mamba_rms_norm", False):
            self.norm = None

    def project_input(self, hidden):
        packed = self.in_proj(hidden * self.in_multiplier)
        widths = (self.width, self.width, self.state_width, self.state_width, self.heads)
        return torch.cat(
            [part * packed.new_tensor(scale) for part, scale in zip(packed.split(widths, -1), self.factors)], -1
        )

    def gate_output(self, y, gate):
        if self.norm is None:
            return y * F.silu(gate)
        return gated_rms_norm(
            y, gate, self.norm.weight, self.width // self.groups, self.epsilon, norm_before_gate=self.before
        )


class _HybridLayer(nn.Module):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__()
        self.self_attn = _FalconAttention(config, index, heads, kv_heads, head_dim, group)
        self.self_attn.key_multiplier = config.get("key_multiplier", 1.0)
        self.mamba = _FalconMixer(config, index, group)
        self.feed_forward = _MLP(config, group)
        self.input_layernorm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.pre_ff_layernorm = _RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.attn_in = config.get("attention_in_multiplier", 1.0)
        self.attn_out = config.get("attention_out_multiplier", 1.0)
        self.ssm_out = config.get("ssm_out_multiplier", 1.0)
        self.mlp_gate, self.mlp_out = config.get("mlp_multipliers") or [1.0, 1.0]

    def forward(self, x, rotations, mask, recurrent_mask, cache):
        h = self.input_layernorm(x)
        ssm = self.mamba(h, recurrent_mask, cache)
        attn = self.self_attn(h * self.attn_in, rotations, mask, cache)
        x = x + (ssm * self.ssm_out + attn * self.attn_out)
        h = self.pre_ff_layernorm(x)
        mlp = self.feed_forward
        return x + mlp.down_proj(F.silu(mlp.gate_proj(h) * self.mlp_gate) * mlp.up_proj(h)) * self.mlp_out


class StandaloneFalconH1(_StandaloneDecoder):
    family = "falcon_h1"
    dispatch_model_masks = True
    layer_class = _HybridLayer
    final_norm_name = "final_layernorm"

    def __init__(self, config):
        if config.get("sliding_window") is not None:
            raise ValueError("Falcon-H1 requires full attention")
        super().__init__({"rms_norm_eps": 1e-5, "num_key_value_heads": 8, **config})

    def prepare_embeddings(self, hidden):
        return hidden * self.config.get("embedding_multiplier", 1.0)

    def project_logits(self, hidden):
        return self.lm_head(hidden) * self.config.get("lm_head_multiplier", 1.0)

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
    ):
        if use_cache and cache is None:
            cache = _HybridCache(self.layer_windows)
        return super().forward(
            input_ids,
            position_ids,
            attention_mask,
            cache,
            use_cache,
            inputs_embeds=inputs_embeds,
            padding=attention_mask,
        )

    def run_layers(self, x, input_ids, rotations, masks, cache, *, padding=None):
        recurrent_mask = None
        if isinstance(padding, torch.Tensor) and padding.ndim == 2 and x.size(1) > 1:
            recurrent_mask = padding[:, -x.size(1) :, None].to(x.dtype)
        for layer in self.model.layers:
            x = layer(x, rotations, masks[None], recurrent_mask, cache)
        return x
