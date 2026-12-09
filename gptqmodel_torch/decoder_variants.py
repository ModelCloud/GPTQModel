# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Arcee, Nemotron, HyperCLOVAX and VaultGemma decoders."""

import math
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from .activations import ACT2FN
from .gemma import StandaloneGemma2, _Gemma2Layer, _GemmaLayer
from .llama import (
    _Attention,
    _Layer,
    _positive_float,
    _RMSNorm,
    _rope_config,
    _rotary,
    _rotary_inv_freq,
    _StandaloneDecoder,
    packed_linear,
)
from .llama_layers import TwoProjectionMLP
from .nn import apply_rotary_prefix, rotary_cos_sin, softcap_logits


class _TwoProjectionMLP(TwoProjectionMLP):
    def __init__(self, config, group):
        super().__init__(
            config["hidden_size"], config["intermediate_size"],
            bias=config.get("mlp_bias", False), linear=partial(packed_linear, config, group_size=group),
        )
        name = config.get("hidden_act", "relu2")
        if name not in ("relu2", "relu", "silu", "gelu"):
            raise ValueError(f"Unsupported two-projection MLP activation {name!r}")
        self.act_fn = ACT2FN[name]


class _Jais2Layer(_Layer):
    mlp_class = _TwoProjectionMLP
    norm_class = nn.LayerNorm


def _unweighted_rms_norm(width, eps):
    return nn.RMSNorm(width, eps=eps, elementwise_affine=False)


class _NanoChatAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.per_head_qk_norm = True
        self.q_norm = _unweighted_rms_norm(head_dim, config["rms_norm_eps"])
        self.k_norm = _unweighted_rms_norm(head_dim, config["rms_norm_eps"])


class _NanoChatMLP(_TwoProjectionMLP):
    up_name = "fc1"
    down_name = "fc2"


class _NanoChatLayer(_Layer):
    attention_class = _NanoChatAttention
    mlp_class = _NanoChatMLP
    norm_class = staticmethod(_unweighted_rms_norm)


class StandaloneNanoChat(_StandaloneDecoder):
    family = "nanochat"
    layer_class = _NanoChatLayer
    norm_class = staticmethod(_unweighted_rms_norm)

    def __init__(self, config):
        settings = {
            "vocab_size": 50304, "hidden_size": 768, "intermediate_size": 8192,
            "num_hidden_layers": 12, "num_attention_heads": 6,
            "rms_norm_eps": 1e-6, "hidden_act": "relu2", "final_logit_softcapping": 15.0,
            **config,
        }
        cap = settings["final_logit_softcapping"]
        if cap is not None:
            _positive_float(cap, "final_logit_softcapping")
        if settings.get("mlp_bias"):
            raise ValueError("NanoChat requires bias-free MLP projections")
        super().__init__(settings)

    def prepare_embeddings(self, hidden):
        return self.text_backbone.norm(hidden)

    def rotary_embeddings(self, position_ids, dtype):
        cos, sin = super().rotary_embeddings(position_ids, dtype)
        return cos, -sin

    def project_logits(self, hidden):
        return softcap_logits(super().project_logits(hidden), self.config["final_logit_softcapping"])


class StandaloneJais2(_StandaloneDecoder):
    family = "jais2"
    layer_class = _Jais2Layer
    norm_class = nn.LayerNorm

    def __init__(self, config):
        super().__init__({
            "hidden_size": 3328, "num_attention_heads": 26, "num_hidden_layers": 32,
            "intermediate_size": 26624, "vocab_size": 150272, "hidden_act": "relu2",
            "mlp_bias": True, "attention_bias": True, **config,
            "rms_norm_eps": config.get("layer_norm_eps", 1e-5),
        })


class _LayerNorm1P(nn.LayerNorm):
    def forward(self, x):
        return F.layer_norm(x, self.normalized_shape, 1 + self.weight, self.bias, self.eps)


class _TwoProjectionLayer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        nn.Module.__init__(self)
        self.self_attn = self.attention_class(config, index, heads, kv_heads, head_dim, group)
        self.mlp = _TwoProjectionMLP(config, group)
        if config["model_type"] == "nemotron":
            norm = _LayerNorm1P
            eps = _positive_float(config.get("norm_eps", 1e-5), "norm_eps")
        else:
            norm = _RMSNorm
            eps = config.get("rms_norm_eps", 1e-5)
        self.input_layernorm = norm(config["hidden_size"], eps=eps)
        self.post_attention_layernorm = norm(config["hidden_size"], eps=eps)


def _partial_rotary_width(config, head_dim, default_factor):
    rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
    factor = _positive_float(
        rope.get("partial_rotary_factor", config.get("partial_rotary_factor", default_factor)), "partial_rotary_factor"
    )
    width = int(factor * head_dim)
    if factor > 1 or width < 2 or width % 2:
        raise ValueError("Partial rotary width must be even and between two and head_dim")
    return width


class LayerRotaryEmbedding(nn.Module):
    def __init__(self, config, head_dims, parameters, *, default_factor=1.0):
        super().__init__()
        self.scales = {}
        for kind, head_dim in head_dims.items():
            settings = parameters.get(kind)
            if not isinstance(settings, dict):
                raise ValueError(f"Expected rotary parameters for {kind}")
            layer_config = dict(config, rope_parameters=settings)
            width = _partial_rotary_width(layer_config, head_dim, default_factor)
            rope = _rope_config(layer_config)
            frequencies = _rotary_inv_freq(width, rope, "cpu")
            # Preserve the CPU-built float32 frequencies through module dtype casts.
            self.register_buffer(f"{kind}_frequency_bits", frequencies.view(torch.int32), persistent=False)
            self.scales[kind] = rope.get("attention_factor", 1.0)

    def initialize_runtime_buffers(self, device):
        self.to(device=device)

    def forward(self, position_ids, dtype):
        rotations = {}
        for kind, scale in self.scales.items():
            frequencies = getattr(self, f"{kind}_frequency_bits").to(position_ids.device).view(torch.float32)
            cos, sin = rotary_cos_sin(position_ids, frequencies, dtype, scale)
            rotations[kind] = (cos.unsqueeze(1), sin.unsqueeze(1))
        return rotations


class _PartialRotaryAttention(_Attention):
    def position_qk(self, q, k, rotations):
        return apply_rotary_prefix(q, *rotations), apply_rotary_prefix(k, *rotations)


class _NemotronLayer(_TwoProjectionLayer):
    attention_class = _PartialRotaryAttention


class StandaloneArcee(_StandaloneDecoder):
    family = "arcee"
    layer_class = _TwoProjectionLayer

    def __init__(self, config):
        super().__init__(
            {
                "hidden_size": 2560,
                "intermediate_size": 18432,
                "num_hidden_layers": 32,
                "vocab_size": 32000,
                "num_attention_heads": 32,
                "rms_norm_eps": 1e-5,
                **config,
            }
        )


class StandaloneNemotron(_StandaloneDecoder):
    family = "nemotron"
    layer_class = _NemotronLayer

    def __init__(self, config):
        super().__init__(
            {
                "hidden_size": 6144,
                "intermediate_size": 24576,
                "num_hidden_layers": 32,
                "vocab_size": 256000,
                "num_attention_heads": 48,
                **config,
            }
        )
        self.rotary_width = _partial_rotary_width(config, self.head_dim, 0.5)
        self.model.norm = _LayerNorm1P(self.config["hidden_size"], eps=config.get("norm_eps", 1e-5))
        self.eval()

    def rotary_embeddings(self, position_ids, dtype):
        return _rotary(position_ids, self.rotary_width, self.rope, dtype)


class _HyperLayer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.self_attn.scale = config.get("attention_multiplier")
        self.multiplier = config.get("residual_multiplier", 1.0)
        width, eps = config["hidden_size"], config.get("rms_norm_eps", 1e-6)
        self.post_norm1 = _RMSNorm(width, eps) if config.get("use_post_norm", True) else nn.Identity()
        self.post_norm2 = _RMSNorm(width, eps) if config.get("use_post_norm", True) else nn.Identity()

    def forward(self, x, rotations, mask, cache):
        delta = self.self_attn(self.input_layernorm(x), rotations, mask, cache)
        x = x + self.multiplier * self.post_norm1(delta)
        return x + self.multiplier * self.post_norm2(self.mlp(self.post_attention_layernorm(x)))


class StandaloneHyperCLOVAX(_StandaloneDecoder):
    family = "hyperclovax"
    layer_class = _HyperLayer

    def __init__(self, config):
        if type(config.get("use_post_norm", True)) is not bool:
            raise ValueError("use_post_norm must be boolean")
        for name in ("residual_multiplier", "embedding_multiplier", "logits_scaling", "attention_multiplier"):
            value = config.get(name, 1.0)
            if name == "attention_multiplier" and value is None:
                continue
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        super().__init__(
            {
                "hidden_size": 4096,
                "intermediate_size": 11008,
                "num_hidden_layers": 32,
                "vocab_size": 32000,
                "num_attention_heads": 32,
                **config,
            }
        )

    def prepare_embeddings(self, hidden):
        return hidden * self.config.get("embedding_multiplier", 1.0)

    def project_logits(self, hidden):
        return super().project_logits(hidden) * self.config.get("logits_scaling", 1.0)


class _VaultGemmaLayer(_GemmaLayer):
    forward = _Gemma2Layer.forward

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.pre_feedforward_layernorm = self.post_attention_layernorm
        self.post_attention_layernorm = nn.Identity()
        self.post_feedforward_layernorm = nn.Identity()


class StandaloneVaultGemma(StandaloneGemma2):
    family = "vaultgemma"
    layer_class = _VaultGemmaLayer

    def __init__(self, config):
        super().__init__(
            {
                "hidden_size": 2304,
                "intermediate_size": 9216,
                "num_hidden_layers": 26,
                "vocab_size": 256000,
                "num_attention_heads": 8,
                **config,
            }
        )
