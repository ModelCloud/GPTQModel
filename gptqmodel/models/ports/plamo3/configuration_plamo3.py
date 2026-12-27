# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""PLaMo 3 Translate configuration normalized at the checkpoint boundary."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from ..configuration import ModelingConfig


_LAYER_TYPES = ("full_attention", "sliding_attention")
_ROPE_TYPES = ("default", "yarn")
_ROPE_FIELDS = {
    "rope_type",
    "rope_theta",
    "partial_rotary_factor",
    "factor",
    "original_max_position_embeddings",
    "beta_fast",
    "beta_slow",
    "truncate",
    "attention_factor",
    "mscale",
    "mscale_all_dim",
}
_YARN_FIELDS = {
    "factor",
    "original_max_position_embeddings",
    "beta_fast",
    "beta_slow",
    "truncate",
    "attention_factor",
    "mscale",
    "mscale_all_dim",
}


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _positive_number(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return float(value)


def _finite_number(value: Any, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _normalize_layer_types(
    layer_types: Any,
    layers: int,
    sliding_window_pattern: int,
) -> list[str]:
    if layer_types is None:
        return [
            "full_attention" if (index + 1) % sliding_window_pattern == 0 else "sliding_attention"
            for index in range(layers)
        ]
    if isinstance(layer_types, (str, bytes)) or not isinstance(layer_types, Sequence):
        raise ValueError("layer_types must be a sequence of attention layer types")
    values = list(layer_types)
    if len(values) != layers:
        raise ValueError(
            f"layer_types must have length {layers}, got {len(values)}"
        )
    unknown = [value for value in values if value not in _LAYER_TYPES]
    if unknown:
        raise ValueError(f"Unsupported layer_types entries: {unknown!r}")
    return values


def _yarn_attention_factor(
    factor: float,
    mscale: float,
    mscale_all_dim: float,
) -> float:
    log_factor = math.log(factor)
    if mscale and mscale_all_dim:
        numerator = 1.0 + 0.1 * mscale * log_factor
        denominator = 1.0 + 0.1 * mscale_all_dim * log_factor
        if denominator <= 0:
            raise ValueError("YaRN mscale_all_dim produces a nonpositive attention factor")
        return numerator / denominator
    return 1.0 + 0.1 * log_factor


def _normalize_rope_parameters(
    *,
    kinds: tuple[str, ...],
    explicit: Mapping[str, Any] | None,
    rope_theta: float,
    rope_local_theta: float,
    rope_scaling_factor: float,
    initial_context_length: int | None,
    head_dim: int,
) -> dict[str, dict[str, Any]]:
    nested: dict[str, Any] = {}
    if explicit is not None:
        if not isinstance(explicit, Mapping):
            raise ValueError("rope_parameters must be a mapping keyed by attention layer type")
        values = dict(explicit)
        unknown_layers = [key for key in values if key not in _LAYER_TYPES]
        if unknown_layers:
            raise ValueError(f"Unknown rope_parameters layer types: {unknown_layers!r}")
        inactive = set(values) - set(kinds)
        if inactive:
            raise ValueError(
                f"rope_parameters names inactive layer types: {sorted(inactive)!r}"
            )
        nested = values

    normalized: dict[str, dict[str, Any]] = {}
    for kind in kinds:
        if kind == "sliding_attention":
            base: dict[str, Any] = {
                "rope_type": "default",
                "rope_theta": float(rope_local_theta),
                "partial_rotary_factor": 1.0,
            }
        elif rope_scaling_factor > 1.0:
            base = {
                "rope_type": "yarn",
                "rope_theta": float(rope_theta),
                "partial_rotary_factor": 1.0,
                "factor": float(rope_scaling_factor),
            }
            if initial_context_length is not None:
                base["original_max_position_embeddings"] = initial_context_length
        else:
            base = {
                "rope_type": "default",
                "rope_theta": float(rope_theta),
                "partial_rotary_factor": 1.0,
            }

        entry: dict[str, Any] | None = None
        if kind in nested:
            raw = nested[kind]
            if isinstance(raw, Mapping):
                entry = dict(raw)
            else:
                raise ValueError(f"rope_parameters[{kind!r}] must be a mapping")

        if entry is not None:
            unknown_fields = set(entry) - _ROPE_FIELDS
            if unknown_fields:
                raise ValueError(
                    f"Unsupported RoPE fields for {kind}: {sorted(unknown_fields)!r}"
                )
            entry_fields = set(entry)
            if "rope_type" not in entry:
                if "factor" in entry and entry["factor"] is not None:
                    explicit_factor = _positive_number(entry["factor"], "factor")
                    if explicit_factor < 1.0:
                        raise ValueError(
                            f"{kind}.factor must be at least 1, got {explicit_factor}"
                        )
                    if explicit_factor == 1.0:
                        # An explicit factor of one overrides a scalar-derived
                        # YaRN configuration and selects ordinary rotary.
                        base = {
                            "rope_type": "default",
                            "rope_theta": base["rope_theta"],
                            "partial_rotary_factor": 1.0,
                        }
                        entry.pop("factor")
                    elif base["rope_type"] == "default":
                        base["rope_type"] = "yarn"
                        if initial_context_length is not None:
                            base["original_max_position_embeddings"] = (
                                initial_context_length
                            )
            else:
                explicit_type = entry["rope_type"]
                if explicit_type == "default":
                    base = {
                        "rope_type": "default",
                        "rope_theta": base["rope_theta"],
                        "partial_rotary_factor": 1.0,
                    }
                elif explicit_type == "yarn" and base["rope_type"] == "default":
                    base = {
                        "rope_type": "yarn",
                        "rope_theta": base["rope_theta"],
                        "partial_rotary_factor": 1.0,
                    }
                    if initial_context_length is not None:
                        base["original_max_position_embeddings"] = (
                            initial_context_length
                        )
            base.update(entry)
            if base.get("rope_type") == "default":
                for field in _YARN_FIELDS:
                    if field not in entry_fields:
                        base.pop(field, None)

        rope_type = base.get("rope_type", "default")
        if rope_type not in _ROPE_TYPES:
            raise ValueError(f"Unsupported RoPE type {rope_type!r} for {kind}")

        if rope_type == "default" and "factor" in base:
            factor = _positive_number(base["factor"], f"{kind}.factor")
            if factor != 1.0:
                raise ValueError(
                    f"Default RoPE for {kind} does not accept factor {factor}"
                )
            base.pop("factor")
        if (
            rope_type == "yarn"
            and base.get("original_max_position_embeddings") is None
        ):
            if initial_context_length is not None:
                base["original_max_position_embeddings"] = initial_context_length
            else:
                raise ValueError(
                    f"YaRN RoPE for {kind} requires original_max_position_embeddings "
                    "or a positive initial_context_length"
                )

        if "rope_theta" not in base:
            raise ValueError(f"Missing rope_theta for {kind}")
        theta = _positive_number(base["rope_theta"], f"{kind}.rope_theta")

        partial = base.get("partial_rotary_factor", 1.0)
        if partial is None:
            partial = 1.0
        partial_value = _finite_number(partial, f"{kind}.partial_rotary_factor")
        if partial_value != 1.0:
            raise ValueError(
                f"partial_rotary_factor for {kind} must be 1.0; partial rotation is unsupported"
            )

        if rope_type == "default":
            yarn_fields = set(base) & _YARN_FIELDS
            if yarn_fields:
                raise ValueError(
                    f"RoPE type 'default' for {kind} does not accept {sorted(yarn_fields)!r}"
                )
            normalized[kind] = {
                "rope_type": "default",
                "rope_theta": theta,
                "partial_rotary_factor": 1.0,
            }
            continue

        if "factor" not in base or base["factor"] is None:
            raise ValueError(f"YaRN RoPE for {kind} is missing factor")
        if (
            "original_max_position_embeddings" not in base
            or base["original_max_position_embeddings"] is None
        ):
            raise ValueError(
                f"YaRN RoPE for {kind} is missing original_max_position_embeddings"
            )
        factor = _positive_number(base["factor"], f"{kind}.factor")
        if factor < 1.0:
            raise ValueError(f"{kind}.factor must be at least 1, got {factor}")
        original = _positive_int(
            base["original_max_position_embeddings"],
            f"{kind}.original_max_position_embeddings",
        )
        if theta <= 1.0:
            raise ValueError(f"YaRN RoPE for {kind} requires rope_theta > 1")

        beta_fast = _positive_number(
            base.get("beta_fast", 32.0), f"{kind}.beta_fast"
        )
        beta_slow = _positive_number(
            base.get("beta_slow", 1.0), f"{kind}.beta_slow"
        )
        if not beta_fast > beta_slow:
            raise ValueError(
                f"YaRN RoPE for {kind} requires beta_fast > beta_slow > 0"
            )

        truncate = base.get("truncate", False)
        if not isinstance(truncate, bool):
            raise ValueError(f"{kind}.truncate must be a boolean, got {truncate!r}")

        log_theta = math.log(theta)
        correction_low = (
            head_dim * math.log(original / (2.0 * math.pi * beta_fast)) / (2.0 * log_theta)
        )
        correction_high = (
            head_dim * math.log(original / (2.0 * math.pi * beta_slow)) / (2.0 * log_theta)
        )
        if truncate:
            correction_low = math.floor(correction_low)
            correction_high = math.ceil(correction_high)
        limit = head_dim / 2.0 - 1.0
        if not (
            0.0 < correction_low < correction_high < limit
        ):
            raise ValueError(
                f"YaRN correction points for {kind} must be strictly increasing inside "
                f"(0, {limit}), got ({correction_low}, {correction_high})"
            )

        mscale = base.get("mscale", 0.0)
        mscale_all_dim = base.get("mscale_all_dim", 0.0)
        mscale = 0.0 if mscale is None else _finite_number(mscale, f"{kind}.mscale")
        mscale_all_dim = (
            0.0
            if mscale_all_dim is None
            else _finite_number(mscale_all_dim, f"{kind}.mscale_all_dim")
        )
        attention_factor = base.get("attention_factor")
        if attention_factor is None:
            attention_factor_value = _yarn_attention_factor(
                factor, mscale, mscale_all_dim
            )
        else:
            attention_factor_value = _positive_number(
                attention_factor, f"{kind}.attention_factor"
            )
            if attention_factor_value <= 0:
                raise ValueError(
                    f"{kind}.attention_factor must be positive, got {attention_factor_value}"
                )

        normalized[kind] = {
            "rope_type": "yarn",
            "rope_theta": theta,
            "partial_rotary_factor": 1.0,
            "factor": factor,
            "original_max_position_embeddings": original,
            "beta_fast": beta_fast,
            "beta_slow": beta_slow,
            "truncate": truncate,
            "attention_factor": attention_factor_value,
            "mscale": mscale,
            "mscale_all_dim": mscale_all_dim,
        }

    return normalized


class Plamo3Config(ModelingConfig):
    """PLaMo 3 Translate decoder configuration."""

    model_type = "plamo3"
    keys_to_ignore_at_inference = ["cache"]
    architectures = ["Plamo3ForCausalLM"]

    def __init__(
        self,
        vocab_size: int = 32000,
        hidden_size: int = 4096,
        intermediate_size: int = 13312,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        num_key_value_heads: int | None = 4,
        head_dim: int | None = 128,
        max_position_embeddings: int = 2048,
        window_size: int = 2048,
        sliding_window_pattern: int = 8,
        initial_context_length: int | None = None,
        rope_theta: float | int = 150000,
        rope_local_theta: float | int = 10000,
        rope_scaling_factor: float | int = 1,
        tie_word_embeddings: bool = True,
        bos_token_id: int | None = 1,
        eos_token_id: int | None = 2,
        pad_token_id: int | None = None,
        rms_norm_eps: float = 1e-6,
        scale_embedding: bool = False,
        use_cache: bool = True,
        tokenizer_class: str = "Plamo3Tokenizer",
        linear_type: str = "normal",
        image_proj_type: str = "linear",
        image_token_id: int | None = None,
        image_feature_size: int | None = None,
        layer_types: Sequence[str] | None = None,
        rope_parameters: Mapping[str, Any] | None = None,
        **kwargs,
    ):
        vocab_size = _positive_int(vocab_size, "vocab_size")
        hidden_size = _positive_int(hidden_size, "hidden_size")
        intermediate_size = _positive_int(intermediate_size, "intermediate_size")
        num_hidden_layers = _positive_int(num_hidden_layers, "num_hidden_layers")
        num_attention_heads = _positive_int(num_attention_heads, "num_attention_heads")
        max_position_embeddings = _positive_int(
            max_position_embeddings, "max_position_embeddings"
        )
        window_size = _positive_int(window_size, "window_size")
        sliding_window_pattern = _positive_int(
            sliding_window_pattern, "sliding_window_pattern"
        )
        if initial_context_length is not None:
            initial_context_length = _positive_int(
                initial_context_length, "initial_context_length"
            )

        if not isinstance(scale_embedding, bool):
            raise ValueError(
                f"scale_embedding must be a boolean, got {scale_embedding!r}"
            )

        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        else:
            num_key_value_heads = _positive_int(
                num_key_value_heads, "num_key_value_heads"
            )
        if num_attention_heads % num_key_value_heads:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )

        if head_dim is None:
            if hidden_size % num_attention_heads:
                raise ValueError(
                    "hidden_size must be divisible by num_attention_heads when head_dim is null"
                )
            head_dim = hidden_size // num_attention_heads
        else:
            head_dim = _positive_int(head_dim, "head_dim")
        if head_dim % 2:
            raise ValueError(f"head_dim must be even, got {head_dim}")

        rms_norm_eps = _positive_number(rms_norm_eps, "rms_norm_eps")

        rope_theta_value = _positive_number(rope_theta, "rope_theta")
        rope_local_theta_value = _positive_number(
            rope_local_theta, "rope_local_theta"
        )
        rope_factor_value = _positive_number(
            rope_scaling_factor, "rope_scaling_factor"
        )
        if rope_factor_value < 1.0:
            raise ValueError(
                f"rope_scaling_factor must be at least 1, got {rope_factor_value}"
            )

        normalized_layer_types = _normalize_layer_types(
            layer_types, num_hidden_layers, sliding_window_pattern
        )
        active_kinds = tuple(dict.fromkeys(normalized_layer_types))

        if "rope_scaling" in kwargs:
            raise ValueError(
                "rope_scaling is not supported; provide rope_parameters keyed by layer type"
            )

        normalized_rope = _normalize_rope_parameters(
            kinds=active_kinds,
            explicit=rope_parameters,
            rope_theta=rope_theta_value,
            rope_local_theta=rope_local_theta_value,
            rope_scaling_factor=rope_factor_value,
            initial_context_length=initial_context_length,
            head_dim=head_dim,
        )

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.window_size = window_size
        self.sliding_window_pattern = sliding_window_pattern
        self.sliding_window = window_size
        self.initial_context_length = initial_context_length
        self.rope_theta = rope_theta
        self.rope_local_theta = rope_local_theta
        self.rope_scaling_factor = rope_scaling_factor
        self.tie_word_embeddings = tie_word_embeddings
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.rms_norm_eps = rms_norm_eps
        self.scale_embedding = scale_embedding
        self.use_cache = use_cache
        self.tokenizer_class = tokenizer_class
        self.linear_type = linear_type
        self.image_proj_type = image_proj_type
        self.image_token_id = image_token_id
        self.image_feature_size = image_feature_size
        self.layer_types = normalized_layer_types
        self.interleaved_sliding_window = [
            None if layer_type == "full_attention" else window_size
            for layer_type in normalized_layer_types
        ]
        self.rope_parameters = normalized_rope

        if not kwargs.get("architectures"):
            kwargs["architectures"] = ["Plamo3ForCausalLM"]
        super().__init__(**kwargs)


__all__ = ["Plamo3Config"]
