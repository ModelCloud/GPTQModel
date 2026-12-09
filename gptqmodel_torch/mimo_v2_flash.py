# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared MiMo V2 text decoding and the Flash split-projection layout."""

import torch
from torch import nn

from .attention import bounded_math_attention
from .checkpoint import CheckpointIndexView, rename_checkpoint_keys
from .decoder_variants import LayerRotaryEmbedding, _PartialRotaryAttention
from .deepseek import _fp32_router_keys, _GroupedExpertDecoder, _RoutedMLP, _validate_groups
from .llama import _FixedRowRMSNorm, _Layer, _positive_float, _positive_int
from .mla import deepseek_v3_topk
from .nn import CUDA_PROJECTION_TILE_ROWS, fixed_row_projection


def _layer_schedule(config, key, legacy, types, default):
    count = config["num_hidden_layers"]
    choices = config.get(key)
    if choices is None:
        pattern = config.get(legacy)
        if pattern is not None:
            if not isinstance(pattern, list) or any(type(bit) is not int or bit not in (0, 1) for bit in pattern):
                raise ValueError(f"MiMo V2 requires binary {legacy} values")
            choices = [types[bit] for bit in pattern]
        else:
            choices = default
    if not isinstance(choices, list) or len(choices) != count or any(choice not in types for choice in choices):
        raise ValueError(f"MiMo V2 requires one supported {key} entry per layer")
    return choices


def _attention_dimensions(config, prefix):
    heads, kv_heads, head_dim, value_dim = (
        _positive_int(config.get(prefix + name, config[name]), prefix + name)
        for name in ("num_attention_heads", "num_key_value_heads", "head_dim", "v_head_dim")
    )
    if heads % kv_heads or head_dim % 2:
        raise ValueError("MiMo V2 requires whole query groups and even Q/K head widths")
    return heads, kv_heads, head_dim, value_dim


class _MiMoV2Attention(_PartialRotaryAttention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        self.kind = config["layer_types"][index]
        sliding = self.kind == "sliding_attention"
        heads, kv_heads, head_dim, value_dim = config["attention_dimensions"][self.kind]
        super().__init__(config, index, heads, kv_heads, head_dim, group, value_head_dim=value_dim)
        sink = config["add_swa_attention_sink_bias" if sliding else "add_full_attention_sink_bias"]
        self.attention_sink_bias = nn.Parameter(torch.zeros(heads)) if sink else None
        self.value_scale = config["attention_value_scale"]
        self.scale = head_dim**-0.5

    def project_qkv(self, hidden):
        q, k, v = super().project_qkv(hidden)
        return q, k, v if self.value_scale is None else v * self.value_scale

    def position_qk(self, q, k, rotations):
        return super().position_qk(q, k, rotations[self.kind])

    def attend(self, q, k, v, mask):
        if self.attention_sink_bias is not None or q.dtype in (torch.float16, torch.bfloat16):
            return bounded_math_attention(q, k, v, mask, self.scale, sinks=self.attention_sink_bias)
        return super().attend(q, k, v, mask)


class _MiMoV2Experts(_RoutedMLP):
    wide_expert_sum = True

    def router_logits(self, tokens):
        return fixed_row_projection(tokens, super().router_logits, CUDA_PROJECTION_TILE_ROWS)

    def route(self, logits):
        config = self.config
        top_k = config["num_experts_per_tok"]
        return deepseek_v3_topk(
            logits, self.gate.e_score_correction_bias, config["n_group"], config["topk_group"], top_k,
            top_k > 1 and config["norm_topk_prob"], config["routed_scaling_factor"],
            stable=True, inactive_score=float("-inf"),
        )


class _MiMoV2Layer(_Layer):
    attention_class = _MiMoV2Attention
    norm_class = _FixedRowRMSNorm

    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        experts = _MiMoV2Experts if config["mlp_layer_types"][index] == "sparse" else None
        super().__init__(config, index, heads, kv_heads, head_dim, group, mlp_class=experts)


class _MiMoV2TextDecoder(_GroupedExpertDecoder):
    layer_class = _MiMoV2Layer
    norm_class = _FixedRowRMSNorm

    def __init__(self, config):
        settings = {
            "num_attention_heads": 64, "num_key_value_heads": 4, "head_dim": 192, "v_head_dim": 128,
            "n_routed_experts": 256, "n_shared_experts": None, "moe_intermediate_size": 2048,
            "num_experts_per_tok": 8, "n_group": 1, "topk_group": 1, "norm_topk_prob": True,
            "attention_value_scale": 0.707, "add_swa_attention_sink_bias": True, "add_full_attention_sink_bias": False,
            "tie_word_embeddings": False, **config,
        }
        layers = _positive_int(settings["num_hidden_layers"], "num_hidden_layers")
        attention_types = ("full_attention", "sliding_attention")
        settings["layer_types"] = _layer_schedule(
            settings, "layer_types", "hybrid_layer_pattern", attention_types,
            [attention_types[int(i != 0 and (i + 1) % 6 != 0)] for i in range(layers)],
        )
        settings["mlp_layer_types"] = _layer_schedule(
            settings, "mlp_layer_types", "moe_layer_freq", ("dense", "sparse"), ["dense", *(["sparse"] * (layers - 1))],
        )
        dimensions = {
            kind: _attention_dimensions(settings, "swa_" if kind == "sliding_attention" else "")
            for kind in dict.fromkeys(settings["layer_types"])
        }
        settings["attention_dimensions"] = dimensions
        window = settings.get("sliding_window_size")
        # The release counts visible previous tokens. The runtime includes the query.
        settings["sliding_window"] = settings.get("sliding_window", 129) if window is None else _positive_int(window, "sliding_window_size") + 1
        settings.setdefault("rms_norm_eps", settings.get("layernorm_epsilon", 1e-5))
        settings["routed_scaling_factor"] = _positive_float(
            1.0 if settings.get("routed_scaling_factor") is None else settings["routed_scaling_factor"],
            "routed_scaling_factor",
        )
        if settings["attention_value_scale"] is not None:
            _positive_float(settings["attention_value_scale"], "attention_value_scale")
        if any(type(settings[key]) is not bool for key in (
            "norm_topk_prob", "add_full_attention_sink_bias", "add_swa_attention_sink_bias",
        )):
            raise ValueError("MiMo V2 router and sink flags must be boolean")
        if (
            settings.get("scoring_func", "sigmoid") != "sigmoid" or settings.get("topk_method", "noaux_tc") != "noaux_tc"
            or settings["n_shared_experts"] not in (None, 0) or settings.get("mlp_bias")
        ):
            raise ValueError("Unsupported MiMo V2 expert layout or router")
        if "sparse" in settings["mlp_layer_types"]:
            _positive_int(settings["n_routed_experts"], "n_routed_experts")
            _positive_int(settings["moe_intermediate_size"], "moe_intermediate_size")
            _validate_groups(settings)
        rotary = settings.get("rope_parameters")
        if rotary is None:
            rotary = {
                "full_attention": {"rope_theta": settings.get("rope_theta", 5_000_000)},
                "sliding_attention": {"rope_theta": settings.get("swa_rope_theta", 10_000)},
            }
        if not isinstance(rotary, dict):
            raise ValueError("MiMo V2 requires a rotary parameter dictionary")
        super().__init__(dict(settings, rope_parameters=None))
        self.config["rope_parameters"] = rotary
        self.rotary = LayerRotaryEmbedding(
            settings, {kind: widths[2] for kind, widths in dimensions.items()},
            rotary, default_factor=0.334,
        )
        self.keep_in_fp32 = _fp32_router_keys(self)

    def rotary_embeddings(self, position_ids, dtype):
        return self.rotary(position_ids, dtype)

    def initialize_runtime_buffers(self, device):
        self.rotary.initialize_runtime_buffers(device)

    def project_logits(self, hidden):
        return fixed_row_projection(hidden, self.lm_head, CUDA_PROJECTION_TILE_ROWS)

    def normalize_checkpoint_index(self, index):
        if any(name.startswith("model.mtp.") for name in index.refs):
            index = CheckpointIndexView({name: ref for name, ref in index.refs.items() if not name.startswith("model.mtp.")})
        index = rename_checkpoint_keys(
            index, lambda name: name.removesuffix("sinks") + "attention_sink_bias" if name.endswith(".self_attn.sinks") else name,
            self.family,
        )
        return super().normalize_checkpoint_index(index)


class StandaloneMiMoV2Flash(_MiMoV2TextDecoder):
    family = "mimo_v2_flash"

    def __init__(self, config):
        super().__init__(config)
        # Each full-attention key head starts its own FP8 row-block grid.
        self.fp8_row_segments = {
            f"model.layers.{index}.self_attn.k_proj.weight": layer.self_attn.head_dim
            for index, layer in enumerate(self.model.layers) if layer.self_attn.kind == "full_attention"
        }
