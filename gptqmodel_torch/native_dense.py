# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Helium, Seed-OSS and StableLM causal decoders."""

import torch
from torch import nn

from .decoder_variants import _partial_rotary_width, _PartialRotaryAttention
from .gptj import _rotate_prefix
from .llama import _MLP, _Attention, _Layer, _positive_float, _rotary, _StandaloneDecoder
from .model_config import rotary_parameters


class _InterleavedRotaryAttention(_Attention):
    def position_qk(self, q, k, rotations):
        return _rotate_prefix(q, *rotations), _rotate_prefix(k, *rotations)


class _InterleavedRotaryLayer(_Layer):
    attention_class = _InterleavedRotaryAttention


class StandaloneHelium(_StandaloneDecoder):
    family = "helium"
    layer_class = _InterleavedRotaryLayer

    def __init__(self, config):
        super().__init__(
            {
                "vocab_size": 48000,
                "hidden_size": 2560,
                "intermediate_size": 7040,
                "num_hidden_layers": 24,
                "num_attention_heads": 20,
                "num_key_value_heads": 20,
                "head_dim": 128,
                "rms_norm_eps": 1e-8,
                "rope_theta": 100000,
                **config,
            }
        )


class StandaloneSeedOss(_StandaloneDecoder):
    family = "seed_oss"

    def __init__(self, config):
        if type(config.get("attention_out_bias", False)) is not bool:
            raise ValueError("attention_out_bias must be boolean")
        super().__init__(
            {
                "vocab_size": 155136,
                "hidden_size": 4096,
                "intermediate_size": 27648,
                "num_hidden_layers": 64,
                "num_attention_heads": 80,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "attention_bias": True,
                **config,
            }
        )


class _PerHeadNorm(nn.Module):
    def __init__(self, heads, head_dim, eps):
        super().__init__()
        self.norms = nn.ModuleList(nn.LayerNorm(head_dim, eps=eps, bias=False) for _ in range(heads))

    def forward(self, values):
        return torch.stack([norm(head) for norm, head in zip(self.norms, values.unbind(1))], dim=1)


class _StableLmAttention(_PartialRotaryAttention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        if config.get("qk_layernorm", False):
            self.q_layernorm = _PerHeadNorm(heads, head_dim, config["layer_norm_eps"])
            self.k_layernorm = _PerHeadNorm(kv_heads, head_dim, config["layer_norm_eps"])
        else:
            self.q_layernorm = self.k_layernorm = nn.Identity()

    def position_qk(self, q, k, rotations):
        return super().position_qk(self.q_layernorm(q), self.k_layernorm(k), rotations)


class _StableLmLayer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        nn.Module.__init__(self)
        self.self_attn = _StableLmAttention(config, index, heads, kv_heads, head_dim, group)
        self.mlp = _MLP(config, group)
        width, eps = config["hidden_size"], config["layer_norm_eps"]
        self.input_layernorm = nn.LayerNorm(width, eps=eps)
        self.parallel_residual = config.get("use_parallel_residual", False)
        if not self.parallel_residual:
            self.post_attention_layernorm = nn.LayerNorm(width, eps=eps)

    def forward(self, x, rotations, mask, cache):
        if not self.parallel_residual:
            return super().forward(x, rotations, mask, cache)
        normed = self.input_layernorm(x)
        return x + self.self_attn(normed, rotations, mask, cache) + self.mlp(normed)


class StandaloneStableLm(_StandaloneDecoder):
    family = "stablelm"
    layer_class = _StableLmLayer

    def __init__(self, config):
        for field in ("use_qkv_bias", "qk_layernorm", "use_parallel_residual"):
            if type(config.get(field, False)) is not bool:
                raise ValueError(f"{field} must be boolean")
        eps = _positive_float(config.get("layer_norm_eps", 1e-5), "layer_norm_eps")
        super().__init__(
            {
                "vocab_size": 50304,
                "hidden_size": 2560,
                "intermediate_size": 6912,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 32,
                **config,
                "layer_norm_eps": eps,
                "attention_bias": config.get("use_qkv_bias", False),
                "mlp_bias": False,
            }
        )
        self.rotary_width = _partial_rotary_width(config, self.head_dim, 0.25)
        self.model.norm = nn.LayerNorm(self.config["hidden_size"], eps=eps)
        self.eval()

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.rotary_width, self.rope, dtype)


class StandaloneStableLmEpoch(StandaloneStableLm):
    def __init__(self, config):
        if config.get("model_type") != "stablelm_epoch" or config.get("architectures") not in (
            None,
            [],
            ["StableLmForCausalLM"],
            ["StableLMEpochForCausalLM"],
        ):
            raise ValueError("Expected a StableLM Epoch causal decoder")
        rope = dict(rotary_parameters(config))
        rope["partial_rotary_factor"] = config.get("rope_pct", 0.25)
        super().__init__(
            {
                **config,
                "model_type": "stablelm",
                "architectures": ["StableLmForCausalLM"],
                "rope_parameters": rope,
                "layer_norm_eps": config.get("norm_eps", 1e-5),
                "qk_layernorm": False,
                "use_parallel_residual": False,
                "hidden_act": "silu",
            }
        )
        self.config.update(model_type="stablelm_epoch", architectures=config.get("architectures"))
