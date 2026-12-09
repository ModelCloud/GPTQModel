# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Solar Open 2 hybrid grouped-query and Kimi Delta Attention."""

from .decoder_variants import _partial_rotary_width, _PartialRotaryAttention
from .kda import _KDADecoder, _KDALayer
from .llama import _positive_int, _rotary, packed_linear


class _SolarOpen2Attention(_PartialRotaryAttention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.g_proj = None
        if config["use_gqa_gate"]:
            self.g_proj = packed_linear(
                config, config["hidden_size"], heads * head_dim, group, config["use_gqa_gate_bias"],
            )

    def position_qk(self, q, k, rotations):
        return (q, k) if rotations is None else super().position_qk(q, k, rotations)

    def attention_context(self, x, q, k, v, mask):
        output = super().attention_context(x, q, k, v, mask)
        if self.g_proj is not None:
            gate = self.g_proj(x).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
            output = output * gate.sigmoid()
        return output


class _SolarOpen2Layer(_KDALayer):
    attention_class = _SolarOpen2Attention


class StandaloneSolarOpen2(_KDADecoder):
    family = "solar_open2"
    layer_class = _SolarOpen2Layer

    def __init__(self, config):
        settings = {
            "rms_norm_eps": 1e-5,
            "head_dim": 128,
            "num_key_value_heads": 8,
            "n_routed_experts": config.get("num_local_experts", 320),
            "n_shared_experts": 1,
            "num_experts_per_tok": 8,
            "first_k_dense_replace": 0,
            "moe_intermediate_size": 1280,
            "routed_scaling_factor": 1.0,
            "norm_topk_prob": True,
            "n_group": 1,
            "topk_group": 1,
            "use_rope": False,
            "use_gqa_gate": True,
            "use_gqa_gate_bias": False,
            "kda_gate_lower_bound": -5.0,
            "kda_allow_neg_eigval": True,
            **config,
        }
        for key in ("n_group", "topk_group"):
            if settings[key] is None:
                settings[key] = 1
        for key in ("use_rope", "use_qk_norm", "use_gqa_gate", "use_gqa_gate_bias"):
            if key in settings and type(settings[key]) is not bool:
                raise ValueError(f"{key} must be a boolean")
        linear = {
            "short_conv_kernel_size": 4,
            "head_dim": settings["head_dim"],
            "num_heads": settings["num_attention_heads"],
            **(settings.get("linear_attn_config") or {}),
        }
        if linear.get("num_kv_heads") is None:
            linear["num_kv_heads"] = linear["num_heads"]
        settings["linear_attn_config"] = linear
        if settings.get("layer_types") is None:
            count = _positive_int(settings.get("num_hidden_layers"), "num_hidden_layers")
            full = settings.get("gqa_layers")
            if full is None:
                interval = _positive_int(settings.get("gqa_interval", 4), "gqa_interval")
                full = range(interval - 1, count, interval)
            if not isinstance(full, (list, tuple, range)) or any(type(i) is not int or not 0 <= i < count for i in full):
                raise ValueError("gqa_layers must contain valid zero-based layer indices")
            settings["layer_types"] = ["full_attention" if i in full else "linear_attention" for i in range(count)]
        super().__init__(settings)
        self.rotary_width = _partial_rotary_width(settings, self.head_dim, 1.0) if settings["use_rope"] else None

    def rotary_embeddings(self, position_ids, dtype):
        if self.rotary_width is not None:
            return _rotary(position_ids, self.rotary_width, self.rope, dtype)
        return None
