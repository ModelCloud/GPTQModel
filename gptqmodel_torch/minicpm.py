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
from .llama import _Attention, _FixedRowRMSNorm, _positive_float, _positive_int, _StandaloneDecoder, packed_linear
from .minicpm_config import minicpm3_config, minicpm_config
from .minicpm_layers import MiniCPMMLP, MiniCPMMoE, MiniCPMRotaryEmbedding, _rotate
from .model_config import mla_config, rotary_parameters
from .nn import CUDA_PROJECTION_TILE_ROWS, fixed_row_projection


class _MiniCPMAttention(_Attention):
    def position_qk(self, q, k, rotations):
        return _rotate(q, *rotations), _rotate(k, *rotations)


class _MiniCPMLayer(_GraniteLayer):
    attention_class = _MiniCPMAttention

    def __init__(self, config, index, heads, kv, dim, group):
        nn.Module.__init__(self)
        self.self_attn = self.attention_class(config, index, heads, kv, dim, group)
        mlp = MiniCPMMoE if config["num_experts"] else MiniCPMMLP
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
        params = dict(rotary_parameters(settings))
        kind = params.setdefault("rope_type", params.pop("type", "default"))
        params.setdefault("rope_theta", settings.get("rope_theta", 10000))
        settings["rope_parameters"] = {"rope_type": "default", "rope_theta": params["rope_theta"]}
        super().__init__(mla_config(settings) if self.family == "minicpm3" else settings)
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
        super().__init__(minicpm_config(config))
        if self.head_dim * self.config["num_attention_heads"] != self.config["hidden_size"]:
            raise ValueError("MiniCPM requires head_dim = hidden_size / num_attention_heads")


class _MiniCPM3Attention(_LatentAttention):
    norm_class = _FixedRowRMSNorm

    def rotate(self, tensor, rotations):
        return _rotate(tensor, *rotations)


class _MiniCPM3Layer(_MiniCPMLayer):
    attention_class = _MiniCPM3Attention
    norm_class = _FixedRowRMSNorm


class StandaloneMiniCPM3(_MiniCPMDecoder):
    family = "minicpm3"
    layer_class = _MiniCPM3Layer
    norm_class = _FixedRowRMSNorm
    round_rotary_tables = True

    def __init__(self, config):
        super().__init__(minicpm3_config(config))

    def project_logits(self, hidden):
        return fixed_row_projection(hidden, super().project_logits, CUDA_PROJECTION_TILE_ROWS)
