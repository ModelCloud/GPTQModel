# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Step-3.7 text configuration primitives owned by the Step-3.7 port."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..configuration import ModelingConfig
from ..rope_parameters import RopeParameters


_DEFAULT_MOE_LAYERS = tuple(range(3, 45))
_LAYER_TYPES = ("full_attention", "sliding_attention")
_ROPE_TYPES = {"default", "linear", "dynamic", "yarn", "longrope", "llama3", "proportional"}


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _normalize_layer_types(layer_types: Any, layers: int, nextn_layers: int) -> list[str] | None:
    if layer_types is None:
        return None
    if not isinstance(layer_types, Sequence) or isinstance(layer_types, (str, bytes)):
        raise ValueError("layer_types must be a sequence of attention layer types")
    values = list(layer_types)
    unknown = [value for value in values if value not in _LAYER_TYPES]
    if unknown:
        raise ValueError(f"Unsupported layer_types entries: {unknown!r}")
    if len(values) not in {layers, layers + nextn_layers}:
        raise ValueError(
            f"layer_types must have length {layers} or {layers + nextn_layers}, got {len(values)}"
        )
    return values


def _normalize_moe_layers(moe_layers_enum: Any, layers: int, use_moe: bool) -> tuple[int, ...]:
    if moe_layers_enum is None:
        values = [index for index in _DEFAULT_MOE_LAYERS if index < layers]
    elif isinstance(moe_layers_enum, str):
        text = moe_layers_enum.strip()
        if not text:
            values = []
        else:
            try:
                values = [int(item.strip()) for item in text.split(",")]
            except ValueError as error:
                raise ValueError(f"Invalid moe_layers_enum string: {moe_layers_enum!r}") from error
    elif isinstance(moe_layers_enum, Sequence) and not isinstance(moe_layers_enum, (bytes, bytearray)):
        values = list(moe_layers_enum)
    else:
        raise ValueError("moe_layers_enum must be a comma-separated string or a sequence of integers")

    explicit = moe_layers_enum is not None
    normalized = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"moe_layers_enum entries must be integers, got {value!r}")
        if value < 0 or value >= layers:
            if explicit:
                raise ValueError(f"moe_layers_enum index {value} is outside [0, {layers})")
            continue
        normalized.append(value)
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"moe_layers_enum contains duplicate indices: {normalized!r}")
    if not use_moe:
        return ()
    return tuple(sorted(normalized))


def _per_type_value(
    value: Any,
    name: str,
    layer_types: list[str] | None,
    kinds: tuple[str, ...],
    *,
    scalar_allowed: bool,
) -> dict[str, Any]:
    if scalar_allowed and not isinstance(value, (list, tuple)):
        return dict.fromkeys(kinds, value)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a scalar or a per-layer sequence")
    values = list(value)
    if layer_types is None:
        raise ValueError(f"{name} is per-layer but layer_types is not defined")
    if len(values) != len(layer_types):
        raise ValueError(f"{name} has length {len(values)}, expected {len(layer_types)}")

    per_kind: dict[str, Any] = {}
    for index, kind in enumerate(layer_types):
        current = values[index]
        if kind in per_kind and per_kind[kind] != current:
            raise ValueError(
                f"{name} disagrees within {kind}: {per_kind[kind]!r} vs {current!r} at layer {index}"
            )
        per_kind[kind] = current
    return {kind: per_kind.get(kind) for kind in kinds}


def _normalize_rope_parameters(
    *,
    layer_types: list[str] | None,
    rope_parameters: RopeParameters | Mapping[str, Any] | None,
    rope_scaling: Mapping[str, Any] | None,
    rope_theta: float | int | Sequence[float | int] | None,
    partial_rotary_factor: float | None,
    partial_rotary_factors: Sequence[float] | None,
    yarn_only_types: Sequence[str] | None,
    head_dim: int,
    sliding_head_dim: int,
) -> tuple[dict[str, dict[str, Any]], Any, list[float] | None, list[str] | None]:
    if rope_parameters is not None and rope_scaling is not None:
        if not isinstance(rope_parameters, Mapping) or not isinstance(rope_scaling, Mapping):
            raise ValueError("rope_parameters and rope_scaling must be mappings")
        if dict(rope_parameters) != dict(rope_scaling):
            raise ValueError("rope_parameters and legacy rope_scaling conflict")

    nested_parameters = None
    flat_parameters = None
    if rope_parameters is not None:
        if not isinstance(rope_parameters, Mapping):
            raise ValueError("rope_parameters must be a mapping")
        values = dict(rope_parameters)
        if values and all(key in _LAYER_TYPES for key in values):
            nested_parameters = values
        elif any(key in _LAYER_TYPES for key in values):
            unknown = [key for key in values if key not in _LAYER_TYPES]
            raise ValueError(f"Unknown rope layer-type keys: {unknown!r}")
        else:
            flat_parameters = values

    nested_scaling = None
    flat_scaling = None
    if rope_scaling is not None:
        if not isinstance(rope_scaling, Mapping):
            raise ValueError("rope_scaling must be a mapping")
        values = dict(rope_scaling)
        if values and all(key in _LAYER_TYPES for key in values):
            nested_scaling = values
        elif any(key in _LAYER_TYPES for key in values):
            unknown = [key for key in values if key not in _LAYER_TYPES]
            raise ValueError(f"Unknown rope_scaling layer-type keys: {unknown!r}")
        else:
            flat_scaling = values

    if layer_types is not None:
        kinds = tuple(dict.fromkeys(layer_types))
    elif nested_parameters is not None:
        kinds = tuple(nested_parameters)
    elif nested_scaling is not None:
        kinds = tuple(nested_scaling)
    else:
        kinds = _LAYER_TYPES

    if yarn_only_types is not None:
        if isinstance(yarn_only_types, (str, bytes)) or not isinstance(yarn_only_types, Sequence):
            raise ValueError("yarn_only_types must be a sequence of layer type names")
        yarn_types = list(yarn_only_types)
        unknown = [value for value in yarn_types if value not in _LAYER_TYPES]
        if unknown:
            raise ValueError(f"Unknown yarn_only_types entries: {unknown!r}")
    else:
        yarn_types = None

    raw_theta = rope_theta if rope_theta is not None else 10_000.0
    theta_by_kind = _per_type_value(
        rope_theta if rope_theta is not None else 10_000.0,
        "rope_theta",
        layer_types,
        kinds,
        scalar_allowed=True,
    )
    if partial_rotary_factors is not None:
        partial_by_kind = _per_type_value(
            partial_rotary_factors,
            "partial_rotary_factors",
            layer_types,
            kinds,
            scalar_allowed=False,
        )
    else:
        partial_value = 1.0 if partial_rotary_factor is None else float(partial_rotary_factor)
        partial_by_kind = dict.fromkeys(kinds, partial_value)

    normalized: dict[str, dict[str, Any]] = {}
    for kind in kinds:
        base: dict[str, Any] = {}
        if nested_parameters is not None and nested_parameters.get(kind) is not None:
            if not isinstance(nested_parameters[kind], Mapping):
                raise ValueError(f"rope_parameters[{kind!r}] must be a mapping")
            base = dict(nested_parameters[kind])
        elif flat_parameters is not None:
            base = dict(flat_parameters)
        elif nested_scaling is not None and nested_scaling.get(kind) is not None:
            if not isinstance(nested_scaling[kind], Mapping):
                raise ValueError(f"rope_scaling[{kind!r}] must be a mapping")
            base = dict(nested_scaling[kind])
        elif flat_scaling is not None and (yarn_types is None or kind in yarn_types):
            base = dict(flat_scaling)

        theta_value = theta_by_kind[kind]
        partial_value = partial_by_kind[kind]
        if "rope_theta" in base:
            if rope_theta is not None and base["rope_theta"] != theta_value:
                raise ValueError(f"rope_theta conflicts with rope_parameters[{kind!r}]")
        else:
            base["rope_theta"] = theta_value
        if "partial_rotary_factor" in base:
            if (partial_rotary_factors is not None or partial_rotary_factor is not None) and float(
                base["partial_rotary_factor"]
            ) != float(partial_value):
                raise ValueError(f"partial_rotary_factor conflicts with rope_parameters[{kind!r}]")
        else:
            base["partial_rotary_factor"] = float(partial_value)

        rope_type = base.setdefault("rope_type", "default")
        if rope_type not in _ROPE_TYPES:
            raise ValueError(f"Unsupported rope_type {rope_type!r} for {kind}")
        if rope_type == "llama3":
            required = (
                "factor",
                "original_max_position_embeddings",
                "low_freq_factor",
                "high_freq_factor",
            )
            missing = [key for key in required if base.get(key) is None]
            if missing:
                raise ValueError(f"Llama-3 RoPE for {kind} is missing {missing!r}")
        partial_value = float(base["partial_rotary_factor"])
        if not 0.0 < partial_value <= 1.0:
            raise ValueError(f"partial_rotary_factor for {kind} must be in (0, 1], got {partial_value}")
        attention_head_dim = sliding_head_dim if kind == "sliding_attention" else head_dim
        if "head_dim" in base and base["head_dim"] != attention_head_dim:
            raise ValueError(f"head_dim conflicts with rope_parameters[{kind!r}]")
        if attention_head_dim != head_dim:
            base["head_dim"] = attention_head_dim
        rotary_dim = int(attention_head_dim * partial_value)
        if rotary_dim <= 0 or rotary_dim % 2:
            raise ValueError(
                f"RoPE width for {kind} must be a positive even integer, got {rotary_dim}"
            )
        normalized[kind] = base

    if isinstance(rope_theta, (list, tuple)):
        serialized_theta = list(rope_theta)
    elif rope_theta is not None:
        serialized_theta = float(raw_theta)
    elif layer_types is not None:
        serialized_theta = [float(normalized[kind]["rope_theta"]) for kind in layer_types]
    else:
        theta_values = {float(params["rope_theta"]) for params in normalized.values()}
        serialized_theta = next(iter(theta_values)) if len(theta_values) == 1 else None
    serialized_partial = (
        [float(value) for value in partial_rotary_factors]
        if partial_rotary_factors is not None
        else None
    )
    return normalized, serialized_theta, serialized_partial, yarn_types


class Step3p7TextBaseConfig(ModelingConfig):
    """Step-3.7 text configuration with published checkpoint defaults."""

    model_type = "step3p5"
    architectures = ["Step3p5ForCausalLM"]
    _count_names = {**ModelingConfig._count_names, "num_attention_groups": "key_value_heads"}
    attribute_map = {"share_expert_dims": "share_expert_dim"}

    vocab_size: int = 128815
    hidden_size: int = 4096
    intermediate_size: int = 11264
    num_hidden_layers: int = 45
    num_attention_heads: int = 64
    num_attention_groups: int = 8
    head_dim: int = 128
    moe_intermediate_size: int = 1280
    moe_num_experts: int = 288
    moe_top_k: int = 8
    share_expert_dim: int = 1280
    max_position_embeddings: int = 128000
    rms_norm_eps: float = 1e-5
    rope_parameters: RopeParameters | dict | None = None
    layer_types: list[str] | None = None
    sliding_window: int | None = None
    norm_expert_weight: bool = True

    def __init__(
        self,
        *,
        hidden_size: int = 4096,
        intermediate_size: int = 11264,
        num_attention_heads: int = 64,
        num_attention_groups: int | None = None,
        num_key_value_heads: int | None = None,
        num_hidden_layers: int = 45,
        max_seq_len: int | None = None,
        max_position_embeddings: int | None = None,
        vocab_size: int = 128815,
        rms_norm_eps: float = 1e-5,
        moe_intermediate_size: int = 1280,
        moe_num_experts: int | None = None,
        moe_top_k: int | None = None,
        experts: int | None = None,
        experts_per_token: int | None = None,
        rope_theta: float | int | Sequence[float | int] | None = None,
        rope_scaling: Mapping[str, Any] | None = None,
        rope_parameters: RopeParameters | Mapping[str, Any] | None = None,
        share_expert_dim: int | None = None,
        share_expert_dims: int | None = None,
        head_dim: int = 128,
        norm_expert_weight: bool = True,
        layer_types: Sequence[str] | None = None,
        sliding_window: int | None = None,
        moe_layers_enum: str | Sequence[int] | None = None,
        num_nextn_predict_layers: int = 0,
        yarn_only_types: Sequence[str] | None = None,
        attention_other_setting: Mapping[str, Any] | None = None,
        swiglu_limits: Sequence[float] | None = None,
        swiglu_limits_shared: Sequence[float] | None = None,
        partial_rotary_factors: Sequence[float] | None = None,
        partial_rotary_factor: float | None = None,
        use_rope_layers: Sequence[bool] | None = None,
        use_moe: bool = True,
        moe_router_activation: str = "sigmoid",
        moe_router_scaling_factor: float = 1.0,
        use_moe_router_bias: bool = True,
        need_fp32_gate: bool = True,
        use_qk_norm: bool = True,
        use_head_wise_attn_gate: bool = True,
        zero_centered: bool = True,
        sink: bool = False,
        moe_layer_offset: int = 0,
        moe_every_n_layer: int = 1,
        initializer_range: float = 0.02,
        attention_dropout: float = 0.0,
        use_cache: bool = True,
        tie_word_embeddings: bool = False,
        pad_token_id: int | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | list[int] | None = None,
        **kwargs,
    ):
        if max_seq_len is None and max_position_embeddings is None:
            max_seq_len = max_position_embeddings = 128000
        elif max_seq_len is None:
            max_seq_len = max_position_embeddings
        elif max_position_embeddings is None:
            max_position_embeddings = max_seq_len
        elif max_seq_len != max_position_embeddings:
            raise ValueError(
                f"Conflicting max_seq_len={max_seq_len} and max_position_embeddings={max_position_embeddings}"
            )

        if share_expert_dim is None and share_expert_dims is None:
            share_expert_dim = 1280
        elif share_expert_dim is None:
            share_expert_dim = share_expert_dims
        elif share_expert_dims is not None and share_expert_dims != share_expert_dim:
            raise ValueError(
                f"Conflicting share_expert_dim={share_expert_dim} and share_expert_dims={share_expert_dims}"
            )

        if num_attention_groups is None and num_key_value_heads is None:
            num_attention_groups = 8
        elif num_attention_groups is None:
            num_attention_groups = num_key_value_heads
        elif num_key_value_heads is not None and num_key_value_heads != num_attention_groups:
            raise ValueError(
                f"Conflicting num_attention_groups={num_attention_groups} and "
                f"num_key_value_heads={num_key_value_heads}"
            )

        if moe_num_experts is None and experts is None:
            moe_num_experts = 288
        elif moe_num_experts is None:
            moe_num_experts = experts
        elif experts is not None and experts != moe_num_experts:
            raise ValueError(f"Conflicting moe_num_experts={moe_num_experts} and experts={experts}")

        if moe_top_k is None and experts_per_token is None:
            moe_top_k = 8
        elif moe_top_k is None:
            moe_top_k = experts_per_token
        elif experts_per_token is not None and experts_per_token != moe_top_k:
            raise ValueError(f"Conflicting moe_top_k={moe_top_k} and experts_per_token={experts_per_token}")

        hidden_size = _positive_int(hidden_size, "hidden_size")
        intermediate_size = _positive_int(intermediate_size, "intermediate_size")
        moe_intermediate_size = _positive_int(moe_intermediate_size, "moe_intermediate_size")
        head_dim = _positive_int(head_dim, "head_dim")
        vocab_size = _positive_int(vocab_size, "vocab_size")
        num_hidden_layers = _positive_int(num_hidden_layers, "num_hidden_layers")
        num_attention_heads = _positive_int(num_attention_heads, "num_attention_heads")
        num_attention_groups = _positive_int(num_attention_groups, "num_attention_groups")
        num_nextn_predict_layers = _nonnegative_int(
            num_nextn_predict_layers, "num_nextn_predict_layers"
        )
        max_seq_len = _positive_int(max_seq_len, "max_seq_len")
        max_position_embeddings = _positive_int(
            max_position_embeddings, "max_position_embeddings"
        )
        share_expert_dim = _positive_int(share_expert_dim, "share_expert_dim")
        moe_num_experts = _positive_int(moe_num_experts, "moe_num_experts")
        moe_top_k = _positive_int(moe_top_k, "moe_top_k")
        if num_attention_heads % num_attention_groups:
            raise ValueError("num_attention_heads must be divisible by num_attention_groups")
        if moe_top_k > moe_num_experts:
            raise ValueError("moe_top_k cannot exceed moe_num_experts")
        if sliding_window is not None:
            sliding_window = _positive_int(sliding_window, "sliding_window")
        if not 0.0 < rms_norm_eps:
            raise ValueError("rms_norm_eps must be positive")

        normalized_layer_types = _normalize_layer_types(
            layer_types, num_hidden_layers, num_nextn_predict_layers
        )
        normalized_moe_layers = _normalize_moe_layers(
            moe_layers_enum, num_hidden_layers, bool(use_moe)
        )

        if moe_router_activation not in {"sigmoid", "softmax"}:
            raise ValueError("moe_router_activation must be 'sigmoid' or 'softmax'")
        if moe_every_n_layer <= 0:
            raise ValueError("moe_every_n_layer must be positive")
        if moe_layer_offset < 0:
            raise ValueError("moe_layer_offset must be non-negative")

        total_layers = num_hidden_layers + num_nextn_predict_layers

        def normalize_limits(values: Sequence[float] | None, name: str) -> list[float]:
            if values is None:
                return [0.0] * num_hidden_layers
            if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
                raise ValueError(f"{name} must be a sequence of non-negative numbers")
            if len(values) not in {num_hidden_layers, total_layers}:
                raise ValueError(
                    f"{name} must have length {num_hidden_layers} or {total_layers}, got {len(values)}"
                )
            result = []
            for value in values:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                    raise ValueError(f"{name} entries must be non-negative numbers, got {value!r}")
                result.append(float(value))
            return result

        normalized_limits = normalize_limits(swiglu_limits, "swiglu_limits")
        normalized_shared_limits = normalize_limits(swiglu_limits_shared, "swiglu_limits_shared")

        if use_rope_layers is None or len(use_rope_layers) == 0:
            normalized_rope_layers = [True] * num_hidden_layers
        else:
            if not isinstance(use_rope_layers, Sequence) or isinstance(use_rope_layers, (str, bytes)):
                raise ValueError("use_rope_layers must be a boolean sequence")
            rope_layers = list(use_rope_layers)
            if len(rope_layers) not in {num_hidden_layers, total_layers}:
                raise ValueError(
                    f"use_rope_layers must have length {num_hidden_layers} or {total_layers}"
                )
            normalized_rope_layers = []
            for value in rope_layers[:num_hidden_layers]:
                if isinstance(value, bool):
                    normalized_rope_layers.append(value)
                elif value in (0, 1):
                    normalized_rope_layers.append(bool(value))
                else:
                    raise ValueError(f"use_rope_layers entries must be boolean, got {value!r}")

        other_head_dim = head_dim
        if attention_other_setting is not None:
            if not isinstance(attention_other_setting, Mapping):
                raise ValueError("attention_other_setting must be a mapping")
            other = dict(attention_other_setting)
            other_heads = other.get("num_attention_heads", num_attention_heads)
            other_groups = other.get("num_attention_groups", num_attention_groups)
            other_head_dim = other.get("head_dim", head_dim)
            _positive_int(other_heads, "attention_other_setting.num_attention_heads")
            _positive_int(other_groups, "attention_other_setting.num_attention_groups")
            _positive_int(other_head_dim, "attention_other_setting.head_dim")
            if other_heads % other_groups:
                raise ValueError(
                    "attention_other_setting heads must be divisible by key-value groups"
                )
        else:
            other = None

        normalized_rope, serialized_theta, serialized_partials, normalized_yarn_types = (
            _normalize_rope_parameters(
                layer_types=normalized_layer_types,
                rope_parameters=rope_parameters,
                rope_scaling=rope_scaling,
                rope_theta=rope_theta,
                partial_rotary_factor=partial_rotary_factor,
                partial_rotary_factors=partial_rotary_factors,
                yarn_only_types=yarn_only_types,
                head_dim=head_dim,
                sliding_head_dim=other_head_dim,
            )
        )

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_attention_groups = num_attention_groups
        self.head_dim = head_dim
        self.rms_norm_eps = float(rms_norm_eps)
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_num_experts = moe_num_experts
        self.moe_top_k = moe_top_k
        self.share_expert_dim = share_expert_dim
        self.max_seq_len = max_seq_len
        self.max_position_embeddings = max_position_embeddings
        self.norm_expert_weight = bool(norm_expert_weight)
        self.layer_types = normalized_layer_types
        self.sliding_window = sliding_window
        self.moe_layers_enum = normalized_moe_layers
        self.num_nextn_predict_layers = num_nextn_predict_layers
        self.yarn_only_types = normalized_yarn_types
        self.attention_other_setting = other
        self.swiglu_limits = normalized_limits
        self.swiglu_limits_shared = normalized_shared_limits
        self.partial_rotary_factors = serialized_partials
        self.partial_rotary_factor = partial_rotary_factor
        self.use_rope_layers = normalized_rope_layers
        self.use_moe = bool(use_moe)
        self.moe_router_activation = moe_router_activation
        self.moe_router_scaling_factor = float(moe_router_scaling_factor)
        self.use_moe_router_bias = bool(use_moe_router_bias)
        self.need_fp32_gate = bool(need_fp32_gate)
        self.use_qk_norm = bool(use_qk_norm)
        self.use_head_wise_attn_gate = bool(use_head_wise_attn_gate)
        self.zero_centered = bool(zero_centered)
        self.sink = bool(sink)
        self.moe_layer_offset = moe_layer_offset
        self.moe_every_n_layer = moe_every_n_layer
        self.rope_theta = serialized_theta
        self.rope_parameters = normalized_rope
        self.initializer_range = float(initializer_range)
        self.attention_dropout = float(attention_dropout)
        self.use_cache = bool(use_cache)
        self.tie_word_embeddings = bool(tie_word_embeddings)
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

        super().__init__(**kwargs)

    @property
    def experts(self) -> int:
        return self.moe_num_experts

    @property
    def experts_per_token(self) -> int:
        return self.moe_top_k

    @property
    def moe_layers(self) -> tuple[int, ...]:
        return tuple(self.moe_layers_enum)

    @property
    def sliding_attention_heads(self) -> int:
        if self.attention_other_setting is None:
            return self.attention_heads
        return int(self.attention_other_setting.get("num_attention_heads", self.attention_heads))

    @property
    def sliding_attention_key_value_heads(self) -> int:
        if self.attention_other_setting is None:
            return self.key_value_heads
        return int(self.attention_other_setting.get("num_attention_groups", self.key_value_heads))

    @property
    def sliding_attention_head_dim(self) -> int:
        if self.attention_other_setting is None:
            return self.head_dim
        return int(self.attention_other_setting.get("head_dim", self.head_dim))

    def convert_rope_params_to_dict(self, **kwargs):
        return kwargs

    def standardize_rope_params(self) -> None:
        return None

    def validate_layer_type(self) -> None:
        layer_types = self.layer_types
        if layer_types is None:
            return
        unknown = [kind for kind in layer_types if kind not in _LAYER_TYPES]
        if unknown:
            raise ValueError(
                f"The `layer_types` entries must be in {_LAYER_TYPES} but got {layer_types}"
            )
        allowed = {self.layers_hidden, self.layers_hidden + self.num_nextn_predict_layers}
        if len(layer_types) not in allowed:
            raise ValueError(
                f"`num_hidden_layers` ({self.layers_hidden}) and "
                f"`num_nextn_predict_layers` ({self.num_nextn_predict_layers}) require "
                f"`layer_types` length {sorted(allowed)}, got {len(layer_types)}"
            )

    def validate(self) -> None:
        for validator in self.__class_validators__:
            if getattr(validator, "__name__", None) != "validate_layer_type":
                validator(self)
        self.validate_layer_type()


__all__ = ["Step3p7TextBaseConfig"]
