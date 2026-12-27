# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration for the IQuest looped Coder decoder."""

from __future__ import annotations

import math

from gptqmodel_torch.activations import ACT2FN

from ..configuration import ModelingConfig


_ROPE_THETA_UNSET = object()


def _positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _positive_float(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite positive number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")
    return value


class IQuestLoopCoderConfig(ModelingConfig):
    model_type = "iquestloopcoder"
    keys_to_ignore_at_inference = ["cache"]

    def __init__(
        self,
        vocab_size=76800,
        hidden_size=5120,
        intermediate_size=27648,
        num_hidden_layers=80,
        loop_num=2,
        loop_window_size=64,
        num_attention_heads=40,
        num_key_value_heads=8,
        head_dim=128,
        max_position_embeddings=8192,
        hidden_act="silu",
        rms_norm_eps=1e-5,
        initializer_range=0.02,
        attention_dropout=0.0,
        attention_bias=False,
        mlp_bias=False,
        use_cache=True,
        tie_word_embeddings=False,
        bos_token_id=1,
        pad_token_id=None,
        eos_token_id=2,
        rope_theta=_ROPE_THETA_UNSET,
        rope_parameters=None,
        rope_scaling=None,
        **kwargs,
    ):
        _positive_int(vocab_size, "vocab_size")
        _positive_int(hidden_size, "hidden_size")
        _positive_int(intermediate_size, "intermediate_size")
        _positive_int(num_hidden_layers, "num_hidden_layers")
        loop_num = _positive_int(loop_num, "loop_num")
        loop_window_size = _positive_int(loop_window_size, "loop_window_size")
        num_attention_heads = _positive_int(num_attention_heads, "num_attention_heads")
        num_key_value_heads = _positive_int(num_key_value_heads, "num_key_value_heads")
        head_dim = _positive_int(head_dim, "head_dim")
        max_position_embeddings = _positive_int(max_position_embeddings, "max_position_embeddings")
        if max_position_embeddings < loop_window_size:
            raise ValueError("max_position_embeddings must cover loop_window_size")
        if head_dim % 2:
            raise ValueError("head_dim must be even")
        if num_attention_heads * head_dim != hidden_size:
            raise ValueError("hidden_size must equal num_attention_heads * head_dim")
        if num_attention_heads % num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if attention_bias is not False:
            raise ValueError("IQuestLoopCoder does not support attention biases")
        if mlp_bias is not False:
            raise ValueError("IQuestLoopCoder does not support MLP biases")
        if tie_word_embeddings is not False:
            raise ValueError("IQuestLoopCoder requires untied embeddings")
        if hidden_act not in ACT2FN:
            raise ValueError(f"Unsupported activation {hidden_act!r}")
        if isinstance(attention_dropout, bool) or not isinstance(attention_dropout, (int, float)):
            raise ValueError("attention_dropout must be numeric")
        if not 0 <= float(attention_dropout) <= 1:
            raise ValueError("attention_dropout must be between zero and one")
        if (
            isinstance(rms_norm_eps, bool)
            or not isinstance(rms_norm_eps, (int, float))
            or not math.isfinite(float(rms_norm_eps))
            or rms_norm_eps <= 0
        ):
            raise ValueError("rms_norm_eps must be positive")

        explicit_rope_theta = rope_theta is not _ROPE_THETA_UNSET
        if not explicit_rope_theta:
            rope_theta = 500000.0
        rope_theta = _positive_float(rope_theta, "rope_theta")
        if rope_parameters is not None and rope_scaling is not None:
            raise ValueError("Specify only one of rope_parameters and rope_scaling")
        raw_rope = rope_parameters if rope_parameters is not None else rope_scaling
        if raw_rope is not None:
            if not isinstance(raw_rope, dict):
                raise ValueError("rotary parameters must be a dictionary")
            allowed = {"type", "rope_type", "rope_theta", "partial_rotary_factor"}
            if raw_rope.keys() - allowed:
                raise ValueError(f"Unsupported rotary fields {sorted(raw_rope.keys() - allowed)}")
            rope_type = raw_rope.get("rope_type", raw_rope.get("type", "default"))
            if "type" in raw_rope and "rope_type" in raw_rope and raw_rope["type"] != raw_rope["rope_type"]:
                raise ValueError("Conflicting rotary type declarations")
            if rope_type != "default":
                raise ValueError("IQuestLoopCoder supports only default rotary embeddings")
            partial = raw_rope.get("partial_rotary_factor", 1.0)
            if isinstance(partial, bool) or not isinstance(partial, (int, float)) or float(partial) != 1.0:
                raise ValueError("IQuestLoopCoder requires full rotary embeddings")
            if "rope_theta" in raw_rope:
                parameter_theta = _positive_float(raw_rope["rope_theta"], "rope_theta")
                if explicit_rope_theta and parameter_theta != rope_theta:
                    raise ValueError("Conflicting rope_theta values")
                rope_theta = parameter_theta

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.loop_num = loop_num
        self.loop_window_size = loop_window_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.hidden_act = hidden_act
        self.rms_norm_eps = float(rms_norm_eps)
        self.initializer_range = float(initializer_range)
        self.attention_dropout = float(attention_dropout)
        self.attention_bias = False
        self.mlp_bias = False
        self.use_cache = bool(use_cache)
        self.rope_theta = rope_theta
        self.rope_parameters = {
            "rope_type": "default",
            "rope_theta": rope_theta,
            "partial_rotary_factor": 1.0,
        }
        super().__init__(
            tie_word_embeddings=False,
            bos_token_id=bos_token_id,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )


__all__ = ["IQuestLoopCoderConfig"]
