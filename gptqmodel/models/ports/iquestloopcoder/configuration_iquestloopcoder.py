# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned configuration for the IQuest looped Coder decoder."""

import math

from huggingface_hub.dataclasses import strict

from gptqmodel_torch.activations import ACT2FN

from ..native.llama.configuration_llama import LlamaConfig


@strict
class IQuestLoopCoderConfig(LlamaConfig):
    """IQuest-Coder-V1-40B-Loop-Instruct configuration."""

    model_type = "iquestloopcoder"
    default_theta = 500000.0

    vocab_size: int = 76800
    hidden_size: int = 5120
    intermediate_size: int = 27648
    num_hidden_layers: int = 80
    num_attention_heads: int = 40
    num_key_value_heads: int = 8
    head_dim: int = 128
    hidden_act: str = "silu"
    max_position_embeddings: int = 8192
    rms_norm_eps: float = 1e-5
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    mlp_bias: bool = False
    loop_num: int = 2
    loop_window_size: int = 64

    def __post_init__(self, **kwargs):
        if self.rope_parameters is None:
            self.rope_parameters = {}
        super().__post_init__(**kwargs)

        if self.attention_bias or self.mlp_bias:
            raise ValueError("iquestloopcoder projections are bias-free")
        if self.tie_word_embeddings:
            raise ValueError("iquestloopcoder uses untied input and output embeddings")
        if self.hidden_act not in ACT2FN:
            raise ValueError(f"Unsupported iquestloopcoder activation {self.hidden_act!r}")
        if type(self.loop_num) is not int or self.loop_num < 1:
            raise ValueError("loop_num must be a positive integer")
        if type(self.loop_window_size) is not int or self.loop_window_size < 1:
            raise ValueError("loop_window_size must be a positive integer")
        if type(self.max_position_embeddings) is not int or self.max_position_embeddings < self.loop_window_size:
            raise ValueError("max_position_embeddings must be at least loop_window_size")
        if (
            type(self.num_attention_heads) is not int
            or type(self.num_key_value_heads) is not int
            or self.num_attention_heads < 1
            or self.num_key_value_heads < 1
            or self.num_attention_heads % self.num_key_value_heads
        ):
            raise ValueError("iquestloopcoder requires divisible positive query/key-value head counts")
        if (
            type(self.head_dim) is not int
            or self.head_dim < 2
            or self.head_dim % 2
            or self.num_attention_heads * self.head_dim != self.hidden_size
        ):
            raise ValueError("iquestloopcoder requires head_dim * attention_heads == hidden_size and an even head_dim")

        rope = self.rope_parameters
        if not isinstance(rope, dict):
            raise ValueError("iquestloopcoder requires a single default rotary configuration")
        if rope.keys() - {"rope_type", "type", "rope_theta", "partial_rotary_factor"}:
            raise ValueError("iquestloopcoder does not support rotary scaling")
        rope_type = rope.get("rope_type", rope.get("type", "default"))
        if rope.get("type", rope_type) != rope_type or rope_type != "default":
            raise ValueError("iquestloopcoder requires default rotary embeddings")
        theta = rope.get("rope_theta", 500000.0)
        if type(theta) not in (int, float) or not math.isfinite(theta) or theta <= 0:
            raise ValueError("rope_theta must be a positive finite number")
        if rope.get("partial_rotary_factor", 1.0) != 1.0:
            raise ValueError("iquestloopcoder rotates the complete attention head")
        self.rope_parameters = {
            "rope_type": "default",
            "rope_theta": float(theta),
            "partial_rotary_factor": 1.0,
        }


__all__ = ["IQuestLoopCoderConfig"]
