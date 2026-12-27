# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Clean-room implementation from cleanroom/sdar/SPEC.md; see NOTICE.
"""Configuration for the SDAR decoder-only diffusion language model."""

from ..configuration import ModelingConfig


def _normalize_rope(rope_scaling, rope_parameters, rope_theta):
    """Normalize legacy ``rope_scaling`` or ``rope_parameters`` to one default rope."""
    if not isinstance(rope_theta, (int, float)) or isinstance(rope_theta, bool) or rope_theta <= 0:
        raise ValueError("SDAR rope theta must be positive")
    source = rope_parameters if rope_parameters is not None else rope_scaling
    if source is None:
        return {"rope_type": "default", "rope_theta": float(rope_theta)}
    if not isinstance(source, dict):
        raise ValueError("SDAR rope scaling must be a dictionary or null")
    kind = source.get("rope_type", source.get("type", "default"))
    if kind != "default":
        raise ValueError("SDAR supports only default rotary embeddings")
    theta = source.get("rope_theta", rope_theta)
    if "partial_rotary_factor" in source and source["partial_rotary_factor"] != 1.0:
        raise ValueError("SDAR requires full rotary dimensions")
    if not isinstance(theta, (int, float)) or isinstance(theta, bool) or theta <= 0:
        raise ValueError("SDAR rope theta must be positive")
    return {"rope_type": "default", "rope_theta": float(theta)}


class SDARConfig(ModelingConfig):
    model_type = "sdar"
    keys_to_ignore_at_inference = ["cache"]

    def __init__(
        self,
        vocab_size=151936,
        hidden_size=4096,
        intermediate_size=22016,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=32,
        head_dim=128,
        hidden_act="silu",
        max_position_embeddings=32768,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=True,
        tie_word_embeddings=False,
        rope_theta=10000.0,
        rope_scaling=None,
        rope_parameters=None,
        attention_bias=False,
        attention_dropout=0.0,
        use_sliding_window=False,
        sliding_window=4096,
        max_window_layers=28,
        bos_token_id=151643,
        eos_token_id=151643,
        pad_token_id=151643,
        fuse_cross_entropy=True,
        layer_types=None,
        **kwargs,
    ):
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads

        for name, value in (
            ("vocab_size", vocab_size),
            ("hidden_size", hidden_size),
            ("intermediate_size", intermediate_size),
            ("num_hidden_layers", num_hidden_layers),
            ("num_attention_heads", num_attention_heads),
            ("num_key_value_heads", num_key_value_heads),
            ("head_dim", head_dim),
            ("max_position_embeddings", max_position_embeddings),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"SDAR {name} must be a positive integer")
        if num_attention_heads % num_key_value_heads:
            raise ValueError("SDAR num_attention_heads must be divisible by num_key_value_heads")
        if head_dim % 2:
            raise ValueError("SDAR head_dim must be even for rotary embeddings")
        if hidden_act != "silu":
            raise ValueError("SDAR supports only the silu hidden activation")
        if not isinstance(rms_norm_eps, (int, float)) or isinstance(rms_norm_eps, bool) or rms_norm_eps <= 0:
            raise ValueError("SDAR rms_norm_eps must be positive")
        if not isinstance(initializer_range, (int, float)) or isinstance(initializer_range, bool) or initializer_range < 0:
            raise ValueError("SDAR initializer_range must be non-negative")
        if not isinstance(attention_dropout, (int, float)) or isinstance(attention_dropout, bool):
            raise ValueError("SDAR attention_dropout must be numeric")
        if attention_dropout < 0 or attention_dropout >= 1:
            raise ValueError("SDAR attention_dropout must be in [0, 1)")
        if use_sliding_window:
            raise ValueError("SDAR sliding-window variants are outside the supported scope")
        if layer_types is None:
            layer_types = ["full_attention"] * num_hidden_layers
        layer_types = list(layer_types)
        if len(layer_types) != num_hidden_layers:
            raise ValueError("SDAR layer_types length must match num_hidden_layers")
        if any(kind != "full_attention" for kind in layer_types):
            raise ValueError("SDAR supports only full attention layers")

        rope_parameters = _normalize_rope(rope_scaling, rope_parameters, rope_theta)
        rope_theta = rope_parameters["rope_theta"]

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_parameters = rope_parameters
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.use_sliding_window = use_sliding_window
        self.sliding_window = sliding_window
        self.max_window_layers = max_window_layers
        self.fuse_cross_entropy = fuse_cross_entropy
        self.layer_types = layer_types

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


__all__ = ["SDARConfig"]
