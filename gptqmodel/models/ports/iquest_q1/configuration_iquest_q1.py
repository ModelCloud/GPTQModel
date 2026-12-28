# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration for the IQuest-Q1 hybrid-attention MoE decoder."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch

from ..configuration import ModelingConfig


_MISSING = object()
_LAYER_TYPES = ("full_attention", "sliding_attention")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _positive_int(value: Any, name: str) -> int:
    if not _is_int(value) or value <= 0:
        raise ValueError(f"`{name}` must be a positive integer, got {value!r}")
    return value


def _nonnegative_int(value: Any, name: str) -> int:
    if not _is_int(value) or value < 0:
        raise ValueError(f"`{name}` must be a nonnegative integer, got {value!r}")
    return value


def _finite_number(
    value: Any,
    name: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
    allow_none: bool = False,
) -> float | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"`{name}` must be a finite number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"`{name}` must be finite, got {value!r}")
    if positive and value <= 0:
        raise ValueError(f"`{name}` must be positive, got {value!r}")
    if nonnegative and value < 0:
        raise ValueError(f"`{name}` must be nonnegative, got {value!r}")
    return value


def _boolean(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"`{name}` must be a boolean, got {value!r}")
    return value


def _normalize_router_dtype(value: Any) -> str:
    if isinstance(value, torch.dtype):
        name = str(value).removeprefix("torch.")
    elif isinstance(value, str):
        name = value.strip().lower().removeprefix("torch.")
    else:
        raise ValueError(f"`moe_router_dtype` must name a floating torch dtype, got {value!r}")

    aliases = {
        "fp32": "float32",
        "float32": "float32",
        "fp16": "float16",
        "float16": "float16",
        "bf16": "bfloat16",
        "bfloat16": "bfloat16",
    }
    normalized = aliases.get(name)
    if normalized is None:
        raise ValueError(f"`moe_router_dtype` must be fp32, fp16, or bf16, got {value!r}")

    return normalized


def _layer_list(value: Any, name: str) -> list[str]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(f"`{name}` must be a sequence of layer types")
    values = list(value)
    invalid = [kind for kind in values if kind not in _LAYER_TYPES]
    if invalid:
        raise ValueError(f"`{name}` has unsupported layer type(s): {invalid}")
    return values


def _index_list(value: Any, name: str, layers: int) -> list[int]:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(f"`{name}` must be a sequence of layer indices")
    values = list(value)
    for index in values:
        if not _is_int(index) or not 0 <= index < layers:
            raise ValueError(f"`{name}` contains invalid layer index {index!r}")
    if len(set(values)) != len(values):
        raise ValueError(f"`{name}` must not contain duplicate layer indices")
    return values


def _rope_type(spec: dict[str, Any], name: str) -> str:
    legacy = spec.get("type")
    current = spec.get("rope_type")
    if legacy is not None and current is not None and legacy != current:
        raise ValueError(f"Conflicting `type` and `rope_type` in `{name}`")
    value = current if current is not None else legacy
    if value is None:
        return "default"
    if not isinstance(value, str):
        raise ValueError(f"`{name}` rope type must be a string")
    return value


def _normalize_rope_parameters(
    rope_parameters: Any,
    rope_scaling: Any,
    *,
    rope_theta: float,
    swa_rope_theta: float,
    partial_factor: float,
) -> dict[str, dict[str, Any]]:
    specs: dict[str, dict[str, Any]] = {
        "full_attention": {},
        "sliding_attention": {},
    }
    flat: dict[str, Any] = {}

    for source, label in ((rope_parameters, "rope_parameters"), (rope_scaling, "rope_scaling")):
        if source is None:
            continue
        if not isinstance(source, dict):
            raise ValueError(f"`{label}` must be a mapping")
        nested = any(key in _LAYER_TYPES for key in source)
        if nested:
            for key, value in source.items():
                if key not in _LAYER_TYPES:
                    raise ValueError(f"Unknown layer type {key!r} in `{label}`")
                if value is None:
                    continue
                if not isinstance(value, dict):
                    raise ValueError(f"`{label}[{key!r}]` must be a mapping")
                specs[key].update(value)
        else:
            flat.update(source)

    if flat:
        for key in _LAYER_TYPES:
            # Flat scaling is the default released behavior for both kinds.
            merged = dict(flat)
            merged.update(specs[key])
            specs[key] = merged

    out: dict[str, dict[str, Any]] = {}
    for kind, theta_default in (
        ("full_attention", rope_theta),
        ("sliding_attention", swa_rope_theta),
    ):
        spec = dict(specs[kind])
        kind_name = f"{kind}.rope_parameters"
        kind_type = _rope_type(spec, kind_name)
        if kind_type != "default":
            raise ValueError(
                f"Unsupported RoPE type {kind_type!r}; IQuest-Q1 supports only default RoPE"
            )
        theta = spec.get("rope_theta", theta_default)
        theta = _finite_number(theta, f"{kind}.rope_theta", positive=True)
        factor = spec.get("partial_rotary_factor", partial_factor)
        factor = _finite_number(factor, f"{kind}.partial_rotary_factor", positive=True)
        if not 0 < factor <= 1:
            raise ValueError("`partial_rotary_factor` must be in (0, 1]")
        if not math.isclose(float(factor), partial_factor, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                "`partial_rotary_factor` must match rotary_dim / head_dim for IQuest-Q1"
            )
        unknown = set(spec) - {"type", "rope_type", "rope_theta", "partial_rotary_factor"}
        if unknown:
            raise ValueError(f"Unsupported RoPE fields for {kind}: {sorted(unknown)}")
        out[kind] = {
            "rope_type": "default",
            "rope_theta": float(theta),
            "partial_rotary_factor": float(partial_factor),
        }
    return out


class IQuestQ1Config(ModelingConfig):
    """Released IQuest-Q1 configuration with canonical runtime fields."""

    model_type = "iquest_q1"
    base_model_prefix = "model"
    is_causal = True
    keys_to_ignore_at_inference = ["cache"]

    def __init__(
        self,
        *,
        vocab_size: int = 160000,
        hidden_size: int = 3072,
        intermediate_size: int = 1536,
        dense_intermediate_size: int = 12288,
        num_hidden_layers: int = 88,
        num_attention_heads: int = 48,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        hidden_act: str = "silu",
        max_position_embeddings: int = 524288,
        rms_norm_eps: float = 1e-6,
        num_experts: int = 256,
        num_experts_per_tok: int = 8,
        mlp_only_layers: Any = _MISSING,
        use_hybrid_layers: bool = True,
        first_layers_types: Any = _MISSING,
        hybrid_layers_types_block: Any = _MISSING,
        num_hybrid_layers_block: int = 21,
        last_layers_types: Any = _MISSING,
        use_sliding_window: bool = True,
        sliding_window: int | None = 4096,
        rope_theta: float = 1000000.0,
        swa_rope_theta: float = 10000.0,
        rotary_dim: int | None = 32,
        rope_parameters: dict[str, Any] | None = None,
        rope_scaling: dict[str, Any] | None = None,
        no_rope_layers: Any = _MISSING,
        enable_sink_attention: bool = True,
        use_over_encoding: bool = False,
        shared_kv_num_layers: int = 0,
        shared_kv_source_begin: int = 0,
        shared_kv_target_begin: int = 0,
        attn_out_scale: float = 1.0,
        ffn_out_scale: float = 0.53881590608,
        first_layer_attn_out_scale: float = 1.0,
        first_layer_ffn_out_scale: float = 1.0,
        softmax_scale: float | None = None,
        logit_scale: float = 1.0,
        moe_router_dtype: str | torch.dtype = "fp32",
        enable_lm_head_fp32: bool = True,
        tie_word_embeddings: bool = False,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        use_cache: bool = True,
        eos_token_id: int | list[int] | None = 0,
        embed_scale: float = 1.0,
        fuse_sink_attention: bool = True,
        num_mtp_layers: int = 0,
        dtype: str | torch.dtype = "bfloat16",
        architectures: list[str] | None = None,
        pad_token_id: int | None = None,
        bos_token_id: int | None = None,
        layer_types: Any = None,
        **kwargs,
    ):
        del layer_types  # Released behavior always derives the schedule.
        kwargs.pop("model_type", None)

        vocab_size = _positive_int(vocab_size, "vocab_size")
        hidden_size = _positive_int(hidden_size, "hidden_size")
        intermediate_size = _positive_int(intermediate_size, "intermediate_size")
        dense_intermediate_size = _positive_int(
            dense_intermediate_size, "dense_intermediate_size"
        )
        num_hidden_layers = _positive_int(num_hidden_layers, "num_hidden_layers")
        num_attention_heads = _positive_int(num_attention_heads, "num_attention_heads")
        num_key_value_heads = _positive_int(num_key_value_heads, "num_key_value_heads")
        head_dim = _positive_int(head_dim, "head_dim")
        if num_attention_heads % num_key_value_heads:
            raise ValueError(
                "`num_attention_heads` must be divisible by `num_key_value_heads`"
            )
        max_position_embeddings = _positive_int(
            max_position_embeddings, "max_position_embeddings"
        )
        rms_norm_eps = _finite_number(rms_norm_eps, "rms_norm_eps", positive=True)
        num_experts = _positive_int(num_experts, "num_experts")
        num_experts_per_tok = _positive_int(num_experts_per_tok, "num_experts_per_tok")
        if num_experts_per_tok > num_experts:
            raise ValueError(
                "`num_experts_per_tok` must not exceed `num_experts`"
            )
        if hidden_act != "silu":
            raise ValueError("IQuest-Q1 only supports the `silu` activation")

        use_hybrid_layers = _boolean(use_hybrid_layers, "use_hybrid_layers")
        use_sliding_window = _boolean(use_sliding_window, "use_sliding_window")
        enable_sink_attention = _boolean(
            enable_sink_attention, "enable_sink_attention"
        )
        use_over_encoding = _boolean(use_over_encoding, "use_over_encoding")
        enable_lm_head_fp32 = _boolean(enable_lm_head_fp32, "enable_lm_head_fp32")
        tie_word_embeddings = _boolean(tie_word_embeddings, "tie_word_embeddings")
        attention_bias = _boolean(attention_bias, "attention_bias")
        if attention_bias:
            raise ValueError("IQuest-Q1 attention projections must be bias-free")
        use_cache = _boolean(use_cache, "use_cache")
        fuse_sink_attention = _boolean(fuse_sink_attention, "fuse_sink_attention")

        if mlp_only_layers is _MISSING:
            mlp_only_layers = [0]
        if no_rope_layers is _MISSING:
            no_rope_layers = []
        mlp_only_layers = _index_list(
            mlp_only_layers, "mlp_only_layers", num_hidden_layers
        )
        no_rope_layers = _index_list(
            no_rope_layers, "no_rope_layers", num_hidden_layers
        )

        if first_layers_types is _MISSING:
            first_layers_types = ["full_attention"]
        if hybrid_layers_types_block is _MISSING:
            hybrid_layers_types_block = [
                "full_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
            ]
        if last_layers_types is _MISSING:
            last_layers_types = ["full_attention"] * 3
        first_layers_types = _layer_list(first_layers_types, "first_layers_types")
        hybrid_layers_types_block = _layer_list(
            hybrid_layers_types_block, "hybrid_layers_types_block"
        )
        last_layers_types = _layer_list(last_layers_types, "last_layers_types")
        num_hybrid_layers_block = _nonnegative_int(
            num_hybrid_layers_block, "num_hybrid_layers_block"
        )
        if use_hybrid_layers and use_sliding_window:
            derived = (
                list(first_layers_types)
                + list(hybrid_layers_types_block) * num_hybrid_layers_block
                + list(last_layers_types)
            )
            if len(derived) != num_hidden_layers:
                raise ValueError(
                    "Expanded hybrid layer schedule length "
                    f"({len(derived)}) must equal `num_hidden_layers` ({num_hidden_layers})"
                )
        else:
            derived = ["full_attention"] * num_hidden_layers

        if use_sliding_window:
            sliding_window = _positive_int(sliding_window, "sliding_window")
        else:
            sliding_window = None

        rope_theta = _finite_number(rope_theta, "rope_theta", positive=True)
        swa_rope_theta = _finite_number(swa_rope_theta, "swa_rope_theta", positive=True)
        if rotary_dim is None:
            rotary_dim = head_dim
        rotary_dim = _positive_int(rotary_dim, "rotary_dim")
        if rotary_dim > head_dim or rotary_dim % 2:
            raise ValueError(
                "`rotary_dim` must be positive, even, and no larger than `head_dim`"
            )
        partial_factor = rotary_dim / head_dim
        normalized_rope = _normalize_rope_parameters(
            rope_parameters,
            rope_scaling,
            rope_theta=rope_theta,
            swa_rope_theta=swa_rope_theta,
            partial_factor=partial_factor,
        )

        attn_out_scale = _finite_number(attn_out_scale, "attn_out_scale", positive=True)
        ffn_out_scale = _finite_number(ffn_out_scale, "ffn_out_scale", positive=True)
        first_layer_attn_out_scale = _finite_number(
            first_layer_attn_out_scale, "first_layer_attn_out_scale", positive=True
        )
        first_layer_ffn_out_scale = _finite_number(
            first_layer_ffn_out_scale, "first_layer_ffn_out_scale", positive=True
        )
        softmax_scale = _finite_number(
            softmax_scale, "softmax_scale", positive=True, allow_none=True
        )
        logit_scale = _finite_number(logit_scale, "logit_scale", positive=True)
        embed_scale = _finite_number(embed_scale, "embed_scale", positive=True)
        attention_dropout = _finite_number(
            attention_dropout, "attention_dropout", nonnegative=True
        )
        moe_router_dtype = _normalize_router_dtype(moe_router_dtype)
        shared_kv_num_layers = _nonnegative_int(
            shared_kv_num_layers, "shared_kv_num_layers"
        )
        shared_kv_source_begin = _nonnegative_int(
            shared_kv_source_begin, "shared_kv_source_begin"
        )
        shared_kv_target_begin = _nonnegative_int(
            shared_kv_target_begin, "shared_kv_target_begin"
        )
        num_mtp_layers = _nonnegative_int(num_mtp_layers, "num_mtp_layers")

        if architectures is None:
            architectures = ["IQuestQ1ForCausalLM"]

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.dense_intermediate_size = dense_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.mlp_only_layers = mlp_only_layers
        self.use_hybrid_layers = use_hybrid_layers
        self.first_layers_types = first_layers_types
        self.hybrid_layers_types_block = hybrid_layers_types_block
        self.num_hybrid_layers_block = num_hybrid_layers_block
        self.last_layers_types = last_layers_types
        self.use_sliding_window = use_sliding_window
        self.sliding_window = sliding_window
        self.rope_theta = rope_theta
        self.swa_rope_theta = swa_rope_theta
        self.rotary_dim = rotary_dim
        self.rope_parameters = normalized_rope
        self.no_rope_layers = no_rope_layers
        self.enable_sink_attention = enable_sink_attention
        self.use_over_encoding = use_over_encoding
        self.shared_kv_num_layers = shared_kv_num_layers
        self.shared_kv_source_begin = shared_kv_source_begin
        self.shared_kv_target_begin = shared_kv_target_begin
        self.attn_out_scale = attn_out_scale
        self.ffn_out_scale = ffn_out_scale
        self.first_layer_attn_out_scale = first_layer_attn_out_scale
        self.first_layer_ffn_out_scale = first_layer_ffn_out_scale
        self.softmax_scale = softmax_scale
        self.logit_scale = logit_scale
        self.moe_router_dtype = moe_router_dtype
        self.enable_lm_head_fp32 = enable_lm_head_fp32
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.eos_token_id = eos_token_id
        self.embed_scale = embed_scale
        self.fuse_sink_attention = fuse_sink_attention
        self.num_mtp_layers = num_mtp_layers
        self.layer_types = derived

        super().__init__(
            architectures=architectures,
            bos_token_id=bos_token_id,
            dtype=dtype,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            use_cache=use_cache,
            **kwargs,
        )
        # Base initialization may expand legacy rope keys; keep the released
        # per-layer-type mapping authoritative after it finishes.
        self.layer_types = derived
        self.rope_parameters = normalized_rope
        self.use_cache = use_cache
        self.tie_word_embeddings = tie_word_embeddings
        self.validate()

    @property
    def expert_width(self) -> int:
        return self.intermediate_size

    @property
    def max_positions(self) -> int:
        return self.max_position_embeddings

    def to_dict(self) -> dict[str, Any]:
        output = super().to_dict()
        if self.transformers_version is not None:
            output["transformers_version"] = self.transformers_version
        return output

    def validate(self) -> None:
        # Re-run the constructor-level invariants after a direct attribute
        # mutation or a load/save round trip.
        _positive_int(self.vocab_size, "vocab_size")
        _positive_int(self.hidden_size, "hidden_size")
        _positive_int(self.intermediate_size, "intermediate_size")
        _positive_int(self.dense_intermediate_size, "dense_intermediate_size")
        _positive_int(self.num_hidden_layers, "num_hidden_layers")
        _positive_int(self.num_attention_heads, "num_attention_heads")
        _positive_int(self.num_key_value_heads, "num_key_value_heads")
        _positive_int(self.head_dim, "head_dim")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                "`num_attention_heads` must be divisible by `num_key_value_heads`"
            )
        if not 0 < self.num_experts_per_tok <= self.num_experts:
            raise ValueError("`num_experts_per_tok` must be within the expert population")
        _finite_number(self.rms_norm_eps, "rms_norm_eps", positive=True)
        _positive_int(self.max_position_embeddings, "max_position_embeddings")
        if self.rotary_dim is None or self.rotary_dim <= 0 or self.rotary_dim > self.head_dim or self.rotary_dim % 2:
            raise ValueError("invalid rotary width")
        if self.hidden_act != "silu":
            raise ValueError("IQuest-Q1 only supports `silu`")
        if self.attention_bias is not False:
            raise ValueError("IQuest-Q1 attention must be bias-free")
        _normalize_router_dtype(self.moe_router_dtype)
        _layer_list(self.first_layers_types, "first_layers_types")
        _layer_list(self.hybrid_layers_types_block, "hybrid_layers_types_block")
        _layer_list(self.last_layers_types, "last_layers_types")
        if not isinstance(self.layer_types, list) or len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("derived `layer_types` must match `num_hidden_layers`")
        if any(kind not in _LAYER_TYPES for kind in self.layer_types):
            raise ValueError("`layer_types` contains an invalid entry")
        _index_list(self.mlp_only_layers, "mlp_only_layers", self.num_hidden_layers)
        _index_list(self.no_rope_layers, "no_rope_layers", self.num_hidden_layers)
        for name in (
            "use_hybrid_layers",
            "use_sliding_window",
            "enable_sink_attention",
            "use_over_encoding",
            "enable_lm_head_fp32",
            "tie_word_embeddings",
            "attention_bias",
            "use_cache",
            "fuse_sink_attention",
        ):
            _boolean(getattr(self, name), name)


__all__ = ["IQuestQ1Config"]
