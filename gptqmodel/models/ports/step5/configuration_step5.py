# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Normalized configuration for the Step-5 Preview text and vision towers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..configuration import ModelingConfig
from ..runtime import PreTrainedConfig


def _parse_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
    raise ValueError(f"{name} must be a boolean or 'true'/'false' string, got {value!r}")


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _nonnegative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _positive_float(name: str, value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return float(value)


@dataclass
class Step5SparseConfig:
    """Normalized sparse-indexer geometry from the checkpoint's sparse_config."""

    enabled: bool = True
    proxy_dim: int = 256
    sparse_indexer_rope_dim: int = 32
    sparse_indexer_use_rope: bool = True
    sparse_indexer_num_heads: int = 16
    sparse_indexer_num_k_heads: int = 1
    sparse_indexer_q_norm_type: str = "rmsnorm"
    sparse_indexer_k_norm_type: str = "layernorm"
    sparse_indexer_csa_z_norm_type: str = "none"
    sparse_indexer_softmax_variant: str = "ssmax"
    sparse_indexer_ssmax_s_granularity: str = "q_head"
    num_provider_groups: int = 4
    topk: int = 512
    region_block_size: int = 8
    compression_method: str = "csa_block_compress"
    attention_impl: str = "sparse_gqa"
    apply_to_layer_types: tuple[str, ...] = ("full_attention",)

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise ValueError(f"sparse_config.enabled must be a boolean, got {self.enabled!r}")
        self.proxy_dim = _positive_int("sparse_config.proxy_dim", self.proxy_dim)
        if self.proxy_dim % 2:
            raise ValueError("sparse_config.proxy_dim must be even")
        self.sparse_indexer_rope_dim = _nonnegative_int(
            "sparse_config.sparse_indexer_rope_dim", self.sparse_indexer_rope_dim
        )
        if self.sparse_indexer_rope_dim > self.proxy_dim or self.sparse_indexer_rope_dim % 2:
            raise ValueError("sparse_config.sparse_indexer_rope_dim must be even and no larger than proxy_dim")
        self.sparse_indexer_use_rope = _parse_bool(
            self.sparse_indexer_use_rope, "sparse_config.sparse_indexer_use_rope"
        )
        self.sparse_indexer_num_heads = _positive_int(
            "sparse_config.sparse_indexer_num_heads", self.sparse_indexer_num_heads
        )
        self.sparse_indexer_num_k_heads = _positive_int(
            "sparse_config.sparse_indexer_num_k_heads", self.sparse_indexer_num_k_heads
        )
        self.num_provider_groups = _positive_int(
            "sparse_config.num_provider_groups", self.num_provider_groups
        )
        if self.sparse_indexer_num_heads % self.num_provider_groups:
            raise ValueError(
                "sparse_config.sparse_indexer_num_heads must be divisible by num_provider_groups"
            )
        self.topk = _positive_int("sparse_config.topk", self.topk)
        self.region_block_size = _positive_int(
            "sparse_config.region_block_size", self.region_block_size
        )
        if isinstance(self.apply_to_layer_types, str):
            types = (self.apply_to_layer_types,)
        else:
            types = tuple(self.apply_to_layer_types)
        if not types:
            raise ValueError("sparse_config.apply_to_layer_types must not be empty")
        self.apply_to_layer_types = tuple(str(item) for item in types)
        for name, value in (
            ("sparse_indexer_q_norm_type", self.sparse_indexer_q_norm_type),
            ("sparse_indexer_k_norm_type", self.sparse_indexer_k_norm_type),
            ("sparse_indexer_csa_z_norm_type", self.sparse_indexer_csa_z_norm_type),
            ("sparse_indexer_softmax_variant", self.sparse_indexer_softmax_variant),
            ("sparse_indexer_ssmax_s_granularity", self.sparse_indexer_ssmax_s_granularity),
            ("compression_method", self.compression_method),
            ("attention_impl", self.attention_impl),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"sparse_config.{name} must be a non-empty string")

    @property
    def heads_per_provider(self) -> int:
        return self.sparse_indexer_num_heads // self.num_provider_groups

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "proxy_dim": self.proxy_dim,
            "sparse_indexer_rope_dim": self.sparse_indexer_rope_dim,
            "sparse_indexer_use_rope": self.sparse_indexer_use_rope,
            "sparse_indexer_num_heads": self.sparse_indexer_num_heads,
            "sparse_indexer_num_k_heads": self.sparse_indexer_num_k_heads,
            "sparse_indexer_q_norm_type": self.sparse_indexer_q_norm_type,
            "sparse_indexer_k_norm_type": self.sparse_indexer_k_norm_type,
            "sparse_indexer_csa_z_norm_type": self.sparse_indexer_csa_z_norm_type,
            "sparse_indexer_softmax_variant": self.sparse_indexer_softmax_variant,
            "sparse_indexer_ssmax_s_granularity": self.sparse_indexer_ssmax_s_granularity,
            "num_provider_groups": self.num_provider_groups,
            "topk": self.topk,
            "region_block_size": self.region_block_size,
            "compression_method": self.compression_method,
            "attention_impl": self.attention_impl,
            "apply_to_layer_types": list(self.apply_to_layer_types),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any] | None) -> "Step5SparseConfig":
        if value is None:
            return cls(enabled=False)
        if not isinstance(value, dict):
            raise ValueError("sparse_config must be a mapping")
        values = dict(value)
        if "num_provider_groups" not in values and "index_tp_size" in values:
            values["num_provider_groups"] = values.pop("index_tp_size")
        if "softmax_variant" in values and "sparse_indexer_softmax_variant" not in values:
            values["sparse_indexer_softmax_variant"] = values.pop("softmax_variant")
        return cls(**values)


def _expand_schedule(
    name: str,
    value: Any,
    count: int,
    default: Any,
    *,
    cast=lambda item: item,
) -> list[Any]:
    if value is None:
        return [cast(default) for _ in range(count)]
    if isinstance(value, (list, tuple)):
        if len(value) != count:
            raise ValueError(f"{name} must have {count} entries, got {len(value)}")
        return [cast(item) for item in value]
    return [cast(value) for _ in range(count)]


class Step5VisionConfig(ModelingConfig):
    model_type = "perception_encoder"
    attribute_map = {
        "layers": "layers_hidden",
        "heads": "attention_heads",
        "width": "hidden_size",
        "use_ln_pre": "use_patch_layernorm",
        "use_ln_post": "use_final_layernorm",
    }

    def __init__(
        self,
        hidden_act: str = "quick_gelu",
        patch_size: int = 14,
        width: int = 1536,
        layers: int = 47,
        heads: int = 16,
        mlp_ratio: float = 8960 / 1536,
        output_dim: int | None = None,
        ls_init_value: float = 0.1,
        drop_path: float = 0.0,
        image_size: int = 728,
        use_abs_posemb: bool = True,
        use_cls_token: bool = False,
        use_rope2d: bool = True,
        pool_type: str = "none",
        attn_pooler_heads: int = 8,
        use_ln_pre: bool = True,
        use_ln_post: bool = False,
        initializer_range: float = 0.02,
        **kwargs,
    ):
        self.hidden_size = _positive_int("vision width", width)
        self.layers_hidden = _positive_int("vision layers", layers)
        self.attention_heads = _positive_int("vision heads", heads)
        self.image_size = _positive_int("vision image_size", image_size)
        self.patch_size = _positive_int("vision patch_size", patch_size)
        if self.hidden_size % self.attention_heads:
            raise ValueError("vision width must be divisible by heads")
        self.hidden_act = hidden_act
        self.mlp_ratio = _positive_float("vision mlp_ratio", mlp_ratio)
        self.output_dim = output_dim
        self.ls_init_value = float(ls_init_value) if ls_init_value is not None else None
        self.drop_path = float(drop_path)
        self.use_abs_posemb = _parse_bool(
            use_abs_posemb, "use_abs_posemb"
        )
        self.use_cls_token = _parse_bool(
            use_cls_token, "use_cls_token"
        )
        self.use_rope2d = _parse_bool(use_rope2d, "use_rope2d")
        self.pool_type = pool_type
        self.attn_pooler_heads = _positive_int("attn_pooler_heads", attn_pooler_heads)
        self.use_patch_layernorm = _parse_bool(use_ln_pre, "use_ln_pre")
        self.use_final_layernorm = _parse_bool(use_ln_post, "use_ln_post")
        self.initializer_range = _positive_float(
            "initializer_range", initializer_range
        )
        if not self.use_rope2d:
            raise ValueError("Step5 vision requires use_rope2d=true")
        super().__init__(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data.pop("layers_hidden", None)
        data.pop("attention_heads", None)
        data.pop("hidden_size", None)
        data.pop("use_patch_layernorm", None)
        data.pop("use_final_layernorm", None)
        data.update(
            {
                "hidden_act": self.hidden_act,
                "patch_size": self.patch_size,
                "width": self.hidden_size,
                "layers": self.layers_hidden,
                "heads": self.attention_heads,
                "mlp_ratio": self.mlp_ratio,
                "output_dim": self.output_dim,
                "ls_init_value": self.ls_init_value,
                "drop_path": self.drop_path,
                "image_size": self.image_size,
                "use_abs_posemb": self.use_abs_posemb,
                "use_cls_token": self.use_cls_token,
                "use_rope2d": self.use_rope2d,
                "pool_type": self.pool_type,
                "attn_pooler_heads": self.attn_pooler_heads,
                "use_ln_pre": self.use_patch_layernorm,
                "use_ln_post": self.use_final_layernorm,
            }
        )
        return data


class Step5TextConfig(ModelingConfig):
    model_type = "step5"
    base_config_key = "text_config"
    keys_to_ignore_at_inference = ["cache"]
    _count_names = {
        "num_attention_groups": "key_value_heads",
        "num_attention_groups_full_attention": "key_value_heads_full_attention",
        "num_attention_groups_sliding_attention": "key_value_heads_sliding_attention",
        "num_experts_per_tok": "experts_per_token",
        "num_nextn_predict_layers": "nextn_predict_layers",
    }
    attribute_map = {
        "moe_num_experts": "experts",
        "moe_top_k": "experts_per_token",
        "moe_intermediate_size": "expert_width",
        "share_expert_dim": "shared_expert_width",
    }

    def __init__(
        self,
        vocab_size: int = 65536,
        hidden_size: int = 5120,
        intermediate_size: int = 13312,
        num_hidden_layers: int = 48,
        num_attention_heads: int = 40,
        num_attention_groups: int = 8,
        num_sliding_attention_heads: int | None = None,
        head_dim: int | None = None,
        head_dim_full_attention: int | None = None,
        head_dim_sliding_attention: int | None = None,
        num_attention_groups_full_attention: int | None = None,
        num_attention_groups_sliding_attention: int | None = None,
        max_seq_len: int = 4096,
        max_position_embeddings: int | None = None,
        tie_word_embeddings: bool = False,
        rms_norm_eps: float = 1e-5,
        use_moe: bool = False,
        moe_intermediate_size: int = 10240,
        moe_num_experts: int = 16,
        moe_top_k: int = 4,
        num_experts_per_tok: int | None = None,
        share_expert_dim: int | None = None,
        rope_theta: float | list[float] | None = 500000,
        rope_scaling: dict[str, Any] | None = None,
        rope_parameters: dict[str, Any] | None = None,
        partial_rotary_factors: float | list[float] | None = None,
        layer_types: list[str] | None = None,
        yarn_only_types: list[str] | None = None,
        num_nextn_predict_layers: int = 0,
        att_impl_type: str = "GQA",
        norm_dtype: str = "bf16",
        norm_expert_weight: bool = True,
        fp32_residual_connection: bool = False,
        use_head_wise_attn_gate: bool = False,
        use_moe_router_bias: bool = False,
        need_fp32_gate: bool = False,
        moe_router_activation: str = "sigmoid",
        moe_router_scaling_factor: float = 1.0,
        moe_layer_list: list[int] | None = None,
        moe_layers_enum: str | None = None,
        sliding_window: int = 512,
        swiglu_limits: float | list[float | None] | None = 7.0,
        swiglu_limits_shared: float | list[float | None] | None = 7.0,
        zero_centered: bool = True,
        initializer_range: float = 0.02,
        attention_other_setting: dict[str, Any] | None = None,
        sparse_config: Step5SparseConfig | dict[str, Any] | None = None,
        **kwargs,
    ):
        self.vocab = _positive_int("vocab_size", vocab_size)
        self.hidden_size = _positive_int("hidden_size", hidden_size)
        self.intermediate_size = _positive_int("intermediate_size", intermediate_size)
        self.layers_hidden = _positive_int("num_hidden_layers", num_hidden_layers)
        self.attention_heads = _positive_int("num_attention_heads", num_attention_heads)
        self.key_value_heads = _positive_int("num_attention_groups", num_attention_groups)
        if self.attention_heads % self.key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_attention_groups")
        self.head_dim = _positive_int(
            "head_dim", head_dim or hidden_size // num_attention_heads
        )
        self.rms_norm_eps = _positive_float(
            "rms_norm_eps", rms_norm_eps
        )
        self.nextn_predict_layers = _nonnegative_int(
            "num_nextn_predict_layers", num_nextn_predict_layers
        )
        total_layers = self.layers_hidden + self.nextn_predict_layers
        if layer_types is None:
            layer_types = ["sliding_attention"] * total_layers
        if len(layer_types) != total_layers:
            raise ValueError(
                f"layer_types must have {total_layers} entries, got {len(layer_types)}"
            )
        layer_types = [str(item) for item in layer_types]
        for item in layer_types:
            if item not in {"sliding_attention", "full_attention"}:
                raise ValueError(f"Unsupported Step5 layer type {item!r}")
        self.layer_types = layer_types

        self.rope_theta = _expand_schedule(
            "rope_theta",
            rope_theta,
            total_layers,
            10000.0,
            cast=lambda value: _positive_float("rope_theta", value),
        )
        self.partial_rotary_factors = _expand_schedule(
            "partial_rotary_factors",
            partial_rotary_factors,
            total_layers,
            1.0,
            cast=lambda value: float(value),
        )
        for factor in self.partial_rotary_factors:
            if not 0 < factor <= 1:
                raise ValueError("partial_rotary_factors must be in (0, 1]")
            width = int(self.head_dim * factor)
            if width <= 0 or width % 2:
                raise ValueError(
                    "partial_rotary_factors must produce a positive even rotary width"
                )

        self._step5_rope_scaling = (
            dict(rope_scaling) if rope_scaling is not None else None
        )
        self.yarn_only_types = (
            list(yarn_only_types)
            if yarn_only_types is not None
            else ["full_attention"]
        )
        self.rope_parameters = self._normalize_rope_parameters(rope_parameters)

        self.att_impl_type = att_impl_type
        self.norm_dtype = str(norm_dtype).lower()
        if self.norm_dtype not in {
            "bf16",
            "bfloat16",
            "fp32",
            "float32",
            "float",
            "fp16",
            "float16",
        }:
            raise ValueError(f"Unsupported norm_dtype {norm_dtype!r}")
        self.norm_expert_weight = _parse_bool(
            norm_expert_weight, "norm_expert_weight"
        )
        self.fp32_residual_connection = _parse_bool(
            fp32_residual_connection, "fp32_residual_connection"
        )
        self.use_head_wise_attn_gate = _parse_bool(
            use_head_wise_attn_gate, "use_head_wise_attn_gate"
        )
        self.use_moe = _parse_bool(use_moe, "use_moe")
        self.moe_router_activation = moe_router_activation
        self.moe_router_scaling_factor = float(moe_router_scaling_factor)
        self.use_moe_router_bias = _parse_bool(
            use_moe_router_bias, "use_moe_router_bias"
        )
        self.need_fp32_gate = _parse_bool(need_fp32_gate, "need_fp32_gate")
        self.zero_centered = _parse_bool(zero_centered, "zero_centered")
        self.initializer_range = _positive_float(
            "initializer_range", initializer_range
        )
        self.sliding_window = _positive_int("sliding_window", sliding_window)
        self.max_position_embeddings = _positive_int(
            "max_position_embeddings",
            max_seq_len if max_position_embeddings is None else max_position_embeddings,
        )
        self.max_seq_len = _positive_int("max_seq_len", max_seq_len)

        if num_experts_per_tok is not None and num_experts_per_tok != moe_top_k:
            raise ValueError("num_experts_per_tok and moe_top_k must agree")
        self.experts = _positive_int("moe_num_experts", moe_num_experts)
        self.experts_per_token = _positive_int("moe_top_k", moe_top_k)
        if self.experts_per_token > self.experts:
            raise ValueError("moe_top_k must not exceed moe_num_experts")
        self.expert_width = _positive_int(
            "moe_intermediate_size", moe_intermediate_size
        )
        self.shared_expert_width = _positive_int(
            "share_expert_dim",
            self.expert_width * self.experts_per_token
            if share_expert_dim is None
            else share_expert_dim,
        )

        self.swiglu_limits = _expand_schedule(
            "swiglu_limits",
            swiglu_limits,
            total_layers,
            7.0,
            cast=lambda value: None if value is None else float(value),
        )
        self.swiglu_limits_shared = _expand_schedule(
            "swiglu_limits_shared",
            swiglu_limits_shared,
            total_layers,
            7.0,
            cast=lambda value: None if value is None else float(value),
        )
        for name, schedule in (
            ("swiglu_limits", self.swiglu_limits),
            ("swiglu_limits_shared", self.swiglu_limits_shared),
        ):
            for limit in schedule:
                if limit is not None and (
                    not math.isfinite(limit) or limit <= 0
                ):
                    raise ValueError(
                        f"{name} entries must be positive finite numbers or None"
                    )

        self.sparse_config = (
            sparse_config
            if isinstance(sparse_config, Step5SparseConfig)
            else Step5SparseConfig.from_dict(sparse_config)
        )
        self.attention_other_setting = (
            dict(attention_other_setting)
            if attention_other_setting is not None
            else None
        )
        self.num_sliding_attention_heads = num_sliding_attention_heads
        self.head_dim_full_attention = head_dim_full_attention
        self.head_dim_sliding_attention = head_dim_sliding_attention
        self.key_value_heads_full_attention = (
            num_attention_groups_full_attention
        )
        self.key_value_heads_sliding_attention = (
            num_attention_groups_sliding_attention
        )

        self._moe_layer_list = self._normalize_moe_layers(
            moe_layer_list, moe_layers_enum
        )
        self.moe_layer_list = self._moe_layer_list

        self._validate_rope_schedule()
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    def _normalize_moe_layers(self, layer_list, layers_enum) -> list[int]:
        parsed = None
        if layers_enum is not None:
            if isinstance(layers_enum, str):
                entries = [
                    item.strip()
                    for item in layers_enum.split(",")
                    if item.strip()
                ]
            else:
                entries = list(layers_enum)
            parsed = [int(item) for item in entries]
            if len(parsed) != len(set(parsed)):
                raise ValueError("moe_layers_enum contains duplicate layer ids")
        if layer_list is not None:
            layer_list = [int(item) for item in layer_list]
            if len(layer_list) != len(set(layer_list)):
                raise ValueError("moe_layer_list contains duplicate layer ids")
            if parsed is not None and sorted(parsed) != sorted(layer_list):
                raise ValueError("moe_layer_list and moe_layers_enum disagree")
            parsed = sorted(layer_list)
        if parsed is None:
            return []
        if any(item < 0 or item >= self.layers_hidden for item in parsed):
            raise ValueError(
                f"MoE layer ids must be in [0, {self.layers_hidden - 1}], got {parsed}"
            )
        return parsed

    def _normalize_rope_parameters(self, explicit):
        if explicit is not None:
            if not isinstance(explicit, dict):
                raise ValueError("rope_parameters must be a mapping")
            declared = set(self.layer_types)
            if explicit and all(
                isinstance(value, dict) for value in explicit.values()
            ):
                parameters = {
                    key: dict(value) for key, value in explicit.items()
                }
                missing = declared - set(parameters)
                if missing:
                    raise ValueError(
                        "rope_parameters is missing layer types: "
                        f"{sorted(missing)}"
                    )
                return parameters
            parameters = {
                layer_type: dict(explicit) for layer_type in declared
            }
            return parameters

        parameters: dict[str, dict[str, Any]] = {}
        scaling = dict(self._step5_rope_scaling or {})
        if scaling:
            scaling["rope_type"] = scaling.get(
                "rope_type", scaling.get("type", "default")
            )
            scaling.pop("type", None)
        for layer_type in ("sliding_attention", "full_attention"):
            indices = [
                index
                for index, value in enumerate(self.layer_types)
                if value == layer_type
            ]
            if not indices:
                continue
            theta = self.rope_theta[indices[0]]
            factor = self.partial_rotary_factors[indices[0]]
            for index in indices[1:]:
                if (
                    self.rope_theta[index] != theta
                    or self.partial_rotary_factors[index] != factor
                ):
                    raise ValueError(
                        "Step5 requires one rope_theta and "
                        "partial_rotary_factor per layer type; "
                        f"{layer_type} entries disagree"
                    )
            params = {
                "rope_type": "default",
                "rope_theta": theta,
                "partial_rotary_factor": factor,
            }
            if scaling and layer_type in self.yarn_only_types:
                params.update(scaling)
                params["rope_type"] = scaling.get("rope_type", "default")
                params["rope_theta"] = theta
                params["partial_rotary_factor"] = factor
            parameters[layer_type] = params
        if explicit is not None:
            for key, value in explicit.items():
                parameters[key] = dict(value)
        return parameters

    def _validate_rope_schedule(self):
        for layer_type, params in self.rope_parameters.items():
            if not params.get("rope_type"):
                raise ValueError(f"Missing rope_type for {layer_type}")
            theta = params.get("rope_theta")
            if theta is None or not math.isfinite(float(theta)) or float(theta) <= 0:
                raise ValueError(f"Invalid rope_theta for {layer_type}")

    def validate_layer_type(self):
        """Allow the MTP suffix to extend ``layer_types`` past the main stack."""

        expected = self.layers_hidden + self.nextn_predict_layers
        if len(self.layer_types) != expected:
            raise ValueError(
                f"layer_types must have {expected} entries, got "
                f"{len(self.layer_types)}"
            )
        for layer_type in self.layer_types:
            if layer_type not in {
                "sliding_attention",
                "full_attention",
            }:
                raise ValueError(
                    f"Unsupported Step5 layer type {layer_type!r}"
                )

    def validate(self) -> None:
        self.validate_architecture()
        self.validate_output_attentions()
        self.validate_rope()
        self.validate_token_ids()
        self.validate_layer_type()

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        for canonical in (
            "experts",
            "expert_width",
            "shared_expert_width",
            "nextn_predict_layers",
            "experts_per_token",
        ):
            data.pop(canonical, None)
        data["moe_num_experts"] = self.experts
        data["moe_top_k"] = self.experts_per_token
        data["moe_intermediate_size"] = self.expert_width
        data["share_expert_dim"] = self.shared_expert_width
        data["num_nextn_predict_layers"] = self.nextn_predict_layers
        data["num_experts_per_tok"] = self.experts_per_token
        data["rope_theta"] = list(self.rope_theta)
        data["partial_rotary_factors"] = list(self.partial_rotary_factors)
        data["layer_types"] = list(self.layer_types)
        data["moe_layer_list"] = list(self.moe_layer_list)
        data["moe_layers_enum"] = ",".join(
            str(item) for item in self.moe_layer_list
        )
        data["swiglu_limits"] = list(self.swiglu_limits)
        data["swiglu_limits_shared"] = list(self.swiglu_limits_shared)
        data["sparse_config"] = self.sparse_config.to_dict()
        data.pop("rope_parameters", None)
        data.pop("rope_scaling", None)
        if self._step5_rope_scaling is not None:
            data["rope_scaling"] = dict(self._step5_rope_scaling)
        else:
            data.pop("rope_scaling", None)
        for internal in (
            "num_sliding_attention_heads",
            "head_dim_full_attention",
            "head_dim_sliding_attention",
            "key_value_heads_full_attention",
            "key_value_heads_sliding_attention",
        ):
            data.pop(internal, None)
        if self.num_sliding_attention_heads is not None:
            data["num_sliding_attention_heads"] = (
                self.num_sliding_attention_heads
            )
        if self.head_dim_full_attention is not None:
            data["head_dim_full_attention"] = self.head_dim_full_attention
        if self.head_dim_sliding_attention is not None:
            data["head_dim_sliding_attention"] = (
                self.head_dim_sliding_attention
            )
        if self.key_value_heads_full_attention is not None:
            data["num_attention_groups_full_attention"] = (
                self.key_value_heads_full_attention
            )
        if self.key_value_heads_sliding_attention is not None:
            data["num_attention_groups_sliding_attention"] = (
                self.key_value_heads_sliding_attention
            )
        return data


class Step5Config(ModelingConfig):
    model_type = "step5_vl"
    sub_configs = {
        "text_config": Step5TextConfig,
        "vision_config": Step5VisionConfig,
    }
    keys_to_ignore_at_inference = ["cache"]

    def __init__(
        self,
        text_config=None,
        vision_config=None,
        projector_bias: bool = False,
        image_token_id: int = 128001,
        image_token_len: int = 169,
        patch_token_len: int = 81,
        understand_projector_stride: int = 2,
        use_im_start_end: bool | str = "true",
        im_start_token: str = "<im_start>",
        im_end_token: str = "<im_end>",
        im_patch_token: str = "<im_patch>",
        vision_select_layer: int = -1,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        self.text_config = self._component("text_config", text_config)
        self.vision_config = self._component("vision_config", vision_config)
        self.projector_bias = _parse_bool(projector_bias, "projector_bias")
        self.image_token_id = int(image_token_id)
        self.image_token_len = _positive_int(
            "image_token_len", image_token_len
        )
        self.patch_token_len = _positive_int(
            "patch_token_len", patch_token_len
        )
        self.understand_projector_stride = _positive_int(
            "understand_projector_stride", understand_projector_stride
        )
        self.use_im_start_end = _parse_bool(
            use_im_start_end, "use_im_start_end"
        )
        self.im_start_token = im_start_token
        self.im_end_token = im_end_token
        self.im_patch_token = im_patch_token
        self.vision_select_layer = int(vision_select_layer)
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    def _component(self, field: str, value):
        if isinstance(value, PreTrainedConfig):
            return value
        return self.sub_configs[field](**(value or {}))

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["text_config"] = self.text_config.to_dict()
        data["vision_config"] = self.vision_config.to_dict()
        data["use_im_start_end"] = "true" if self.use_im_start_end else "false"
        return data


__all__ = [
    "Step5Config",
    "Step5SparseConfig",
    "Step5TextConfig",
    "Step5VisionConfig",
]
