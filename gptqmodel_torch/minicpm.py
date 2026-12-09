# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""MiniCPM decoders with scaled residuals, rotary tables, and packed projections."""

import math
from functools import partial
from types import SimpleNamespace

import torch
from torch import nn

from .activations import ACT2FN
from .deepseek import _LatentAttention
from .granite import _GraniteLayer
from .llama import _Attention, _positive_float, _positive_int, _RMSNorm, _StandaloneDecoder, packed_linear
from .minicpm_layers import MiniCPMMLP, MiniCPMMoE, MiniCPMRotaryEmbedding, _rotate
from .nn import CUDA_PROJECTION_TILE_ROWS, fixed_row_projection


class _MiniCPMAttention(_Attention):
    def position_qk(self, q, k, rotations):
        return _rotate(q, *rotations), _rotate(k, *rotations)


class _MiniCPMLayer(_GraniteLayer):
    attention_class = _MiniCPMAttention

    def __init__(self, config, index, heads, kv, dim, group):
        nn.Module.__init__(self)
        self.self_attn = self.attention_class(config, index, heads, kv, dim, group)
        mlp = MiniCPMMoE if config.get("num_experts") else MiniCPMMLP
        self.mlp = mlp(SimpleNamespace(**config), linear=partial(packed_linear, config, group_size=group))
        self.input_layernorm = self.norm_class(config["hidden_size"], config["rms_norm_eps"])
        self.post_attention_layernorm = self.norm_class(config["hidden_size"], config["rms_norm_eps"])
        self.residual_multiplier = config["scale_depth"] / math.sqrt(config["num_hidden_layers"])


class _MiniCPMDecoder(_StandaloneDecoder):
    layer_class = _MiniCPMLayer
    round_rotary_tables = False

    def __init__(self, settings):
        for field in ("scale_emb", "scale_depth", "dim_model_base"):
            _positive_float(settings[field], field)
        if settings["hidden_act"] not in ACT2FN or settings.get("mlp_bias"):
            raise ValueError("MiniCPM requires a supported activation and bias-free MLP projections")
        params = dict(settings.get("rope_parameters") or settings.get("rope_scaling") or {})
        kind = params.setdefault("rope_type", params.pop("type", "default"))
        params.setdefault("rope_theta", settings.get("rope_theta", 10000))
        settings["rope_parameters"] = {"rope_type": "default", "rope_theta": params["rope_theta"]}
        super().__init__(settings)
        if kind not in ("default", "linear", "longrope", "dynamic"):
            raise ValueError(f"Unsupported MiniCPM rotary type {kind!r}")
        if kind in ("linear", "dynamic") and (
            _positive_float(params.get("factor"), "factor") <= 1 or (kind == "dynamic" and self.head_dim <= 2)
        ):
            raise ValueError("MiniCPM scaled rotary requires factor > 1 and dynamic RoPE requires head_dim > 2")
        maximum = _positive_int(settings["max_position_embeddings"], "max_position_embeddings")
        if kind == "longrope":
            original = _positive_int(
                params.get("original_max_position_embeddings"), "original_max_position_embeddings"
            )
            if original <= 1:
                raise ValueError("MiniCPM LongRoPE requires original_max_position_embeddings > 1")
            for field in ("long_factor", "short_factor"):
                values = params.get(field)
                if not isinstance(values, list) or len(values) != self.head_dim // 2:
                    raise ValueError(f"{field} must contain one value per rotary pair")
                for value in values:
                    _positive_float(value, field)
            ratio = maximum / original
            default_gain = math.sqrt(1 + math.log(ratio) / math.log(original)) if ratio > 1 else 1.0
            params["attention_factor"] = _positive_float(
                params.get("attention_factor", default_gain), "attention_factor"
            )
        self.config["rope_parameters"] = params
        self.rotary = MiniCPMRotaryEmbedding(
            SimpleNamespace(rope_parameters=params, head_dim=self.head_dim, max_position_embeddings=maximum),
            longrope_scale_positions=self.round_rotary_tables,
        )
        self.context_rotary = kind == "dynamic" or (
            kind == "longrope" and params["long_factor"] != params["short_factor"]
        )
        self.eval()

    def embed(self, input_ids):
        return super().embed(input_ids) * self.config["scale_emb"]

    def project_logits(self, hidden):
        return self.lm_head(hidden / (self.config["hidden_size"] / self.config["dim_model_base"])).float()

    def _rotary_tables(self, position_ids, dtype, length=None):
        operands = position_ids.new_empty((), dtype=dtype if self.round_rotary_tables else torch.float32)
        return self.rotary(operands, position_ids, seq_len=length)

    def rotary_embeddings(self, position_ids, dtype):
        return self._rotary_tables(position_ids, dtype)

    def rotary_embeddings_for_step(self, position_ids, dtype, cache):
        length = position_ids.shape[-1]
        if cache is None or not self.context_rotary:
            return self.rotary_embeddings(position_ids, dtype)
        if getattr(cache, "is_paged_dispatch_cache", False):
            lengths = [req.position + length for req in cache.requests]
            if len(set(lengths)) > 1:
                positions = position_ids.expand(len(lengths), -1)
                tables = [self._rotary_tables(row, dtype, end) for row, end in zip(positions.split(1), lengths)]
                return tuple(torch.cat(parts, dim=0) for parts in zip(*tables))
            end = lengths[0]
        else:
            end = cache.get_seq_length() + length
        return self._rotary_tables(position_ids, dtype, end)

    def continuous_dispatch(self, **kwargs):
        dispatcher = super().continuous_dispatch(**kwargs)
        dispatcher.full_prefill = self.context_rotary
        return dispatcher


class StandaloneMiniCPM(_MiniCPMDecoder):
    family = "minicpm"

    def __init__(self, config):
        count = config.get("num_experts", 0)
        top = config.get("num_experts_per_tok", 0)
        if (
            type(count) is not int
            or type(top) is not int
            or count < 0
            or not ((count == 0 and top == 0) or 1 <= top <= count)
        ):
            raise ValueError("MiniCPM requires 1 <= num_experts_per_tok <= num_experts with experts enabled")
        super().__init__({
            "vocab_size": 32000,
            "hidden_size": 4096,
            "num_attention_heads": 32,
            "num_hidden_layers": 32,
            "intermediate_size": 11008,
            "tie_word_embeddings": True,
            "scale_emb": 1,
            "scale_depth": 1,
            "dim_model_base": 1,
            "max_position_embeddings": 2048,
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
            "pretraining_tp": 1,
            **config,
        })
        if self.head_dim * self.config["num_attention_heads"] != self.config["hidden_size"]:
            raise ValueError("MiniCPM requires head_dim = hidden_size / num_attention_heads")


class _MiniCPM3RMSNorm(_RMSNorm):
    def forward(self, hidden):
        return fixed_row_projection(hidden, super().forward, CUDA_PROJECTION_TILE_ROWS)


class _MiniCPM3Attention(_LatentAttention):
    norm_class = _MiniCPM3RMSNorm

    def rotate(self, tensor, rotations):
        return _rotate(tensor, *rotations)


class _MiniCPM3Layer(_MiniCPMLayer):
    attention_class = _MiniCPM3Attention
    norm_class = _MiniCPM3RMSNorm


class StandaloneMiniCPM3(_MiniCPMDecoder):
    family = "minicpm3"
    layer_class = _MiniCPM3Layer
    norm_class = _MiniCPM3RMSNorm
    round_rotary_tables = True

    def __init__(self, config):
        settings = {
            "vocab_size": 73448,
            "hidden_size": 2560,
            "num_attention_heads": 40,
            "num_hidden_layers": 62,
            "intermediate_size": 6400,
            "tie_word_embeddings": True,
            "scale_emb": 12,
            "scale_depth": 1.4,
            "dim_model_base": 256,
            "max_position_embeddings": 32768,
            "rms_norm_eps": 1e-5,
            "hidden_act": "silu",
            "pretraining_tp": 1,
            "kv_lora_rank": 256,
            "q_lora_rank": 768,
            "qk_nope_head_dim": 64,
            "qk_rope_head_dim": 32,
            **config,
        }
        width = _positive_int(settings["hidden_size"], "hidden_size")
        heads = _positive_int(settings["num_attention_heads"], "num_attention_heads")
        layers = _positive_int(settings["num_hidden_layers"], "num_hidden_layers")
        if width % heads or settings.get("num_key_value_heads", heads) not in (None, heads):
            raise ValueError("MiniCPM3 requires a whole number of channels and one expanded KV head per query head")
        if any(settings.get(key) for key in ("num_experts", "num_experts_per_tok", "n_routed_experts")):
            raise ValueError("MiniCPM3 requires dense feed-forward layers")
        for field, default in (
            ("v_head_dim", width // heads), ("scale_depth", math.sqrt(layers)), ("dim_model_base", width),
            ("pretraining_tp", 1),
        ):
            if settings.get(field) is None:
                settings[field] = default
        for field in ("qk_nope_head_dim", "qk_rope_head_dim", "kv_lora_rank", "v_head_dim"):
            _positive_int(settings[field], field)
        if settings["q_lora_rank"] is not None:
            _positive_int(settings["q_lora_rank"], "q_lora_rank")
        # The serialized head_dim can include the unrotated query channels.
        settings["head_dim"] = settings["qk_rope_head_dim"]
        super().__init__(settings)

    def project_logits(self, hidden):
        return fixed_row_projection(hidden, super().project_logits, CUDA_PROJECTION_TILE_ROWS)
