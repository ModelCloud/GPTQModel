# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections.abc import Sequence

from ..runtime import PreTrainedConfig


_MISSING = object()
_KINDS = ("full_attention", "sliding_attention")
_ROPE_TYPES = ("default", "llama3")


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_bool(value, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1", "yes"):
            return True
        if text in ("false", "0", "no"):
            return False
    raise ValueError(f"`{name}` must be a boolean or boolean string, got {value!r}")


def _positive_int(value, name: str) -> int:
    if not _is_int(value) or value <= 0:
        raise ValueError(f"`{name}` must be a positive integer, got {value!r}")
    return value


def _nonnegative_int(value, name: str) -> int:
    if not _is_int(value) or value < 0:
        raise ValueError(f"`{name}` must be a nonnegative integer, got {value!r}")
    return value


def _finite_number(value, name: str, *, positive: bool = False, nonnegative: bool = False) -> float:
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


def _as_sequence(value):
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return list(value)
    return None


def _normalize_schedule(value, name: str, length: int, validator):
    values = _as_sequence(value)
    if values is None:
        return [validator(value, name)] * length
    if len(values) != length:
        raise ValueError(f"`{name}` must have {length} entries, got {len(values)}")
    return [validator(item, f"{name}[{index}]") for index, item in enumerate(values)]


class Step5SparseConfig:
    """Validated sparse-indexer settings for a Step-5 text config."""

    def __init__(
        self,
        enabled=True,
        proxy_dim=256,
        sparse_indexer_rope_dim=32,
        sparse_indexer_use_rope=True,
        sparse_indexer_num_heads=16,
        sparse_indexer_num_k_heads=1,
        sparse_indexer_q_norm_type="rmsnorm",
        sparse_indexer_k_norm_type="layernorm",
        sparse_indexer_csa_z_norm_type="none",
        sparse_indexer_softmax_variant="ssmax",
        sparse_indexer_ssmax_s_granularity="q_head",
        num_provider_groups=4,
        topk=512,
        region_block_size=8,
        compression_method="csa_block_compress",
        attention_impl="sparse_gqa",
        apply_to_layer_types=None,
        **kwargs,
    ):
        del kwargs
        self.enabled = _parse_bool(enabled, "sparse_config.enabled")
        self.proxy_dim = _positive_int(proxy_dim, "sparse_config.proxy_dim")
        if self.proxy_dim % 2:
            raise ValueError("`sparse_config.proxy_dim` must be even")
        self.sparse_indexer_rope_dim = _positive_int(
            sparse_indexer_rope_dim, "sparse_config.sparse_indexer_rope_dim"
        )
        if self.sparse_indexer_rope_dim % 2:
            raise ValueError("`sparse_config.sparse_indexer_rope_dim` must be even")
        if self.sparse_indexer_rope_dim > self.proxy_dim:
            raise ValueError(
                "`sparse_config.sparse_indexer_rope_dim` must not exceed `proxy_dim`"
            )
        self.sparse_indexer_use_rope = _parse_bool(
            sparse_indexer_use_rope, "sparse_config.sparse_indexer_use_rope"
        )
        self.sparse_indexer_num_heads = _positive_int(
            sparse_indexer_num_heads, "sparse_config.sparse_indexer_num_heads"
        )
        self.sparse_indexer_num_k_heads = _positive_int(
            sparse_indexer_num_k_heads, "sparse_config.sparse_indexer_num_k_heads"
        )
        if self.sparse_indexer_num_k_heads != 1:
            raise ValueError("Step-5 sparse indexing supports exactly one key head")
        self.sparse_indexer_q_norm_type = sparse_indexer_q_norm_type
        self.sparse_indexer_k_norm_type = sparse_indexer_k_norm_type
        self.sparse_indexer_csa_z_norm_type = sparse_indexer_csa_z_norm_type
        self.sparse_indexer_softmax_variant = sparse_indexer_softmax_variant
        self.sparse_indexer_ssmax_s_granularity = sparse_indexer_ssmax_s_granularity
        for name, value, allowed in (
            ("sparse_indexer_q_norm_type", self.sparse_indexer_q_norm_type, {"rmsnorm"}),
            ("sparse_indexer_k_norm_type", self.sparse_indexer_k_norm_type, {"layernorm"}),
            ("sparse_indexer_csa_z_norm_type", self.sparse_indexer_csa_z_norm_type, {"none"}),
            ("sparse_indexer_softmax_variant", self.sparse_indexer_softmax_variant, {"ssmax"}),
            ("sparse_indexer_ssmax_s_granularity", self.sparse_indexer_ssmax_s_granularity, {"q_head"}),
            ("compression_method", compression_method, {"csa_block_compress"}),
            ("attention_impl", attention_impl, {"sparse_gqa"}),
        ):
            if value not in allowed:
                raise ValueError(f"Unsupported `{name}`: {value!r}")
        self.num_provider_groups = _positive_int(
            num_provider_groups, "sparse_config.num_provider_groups"
        )
        if self.sparse_indexer_num_heads % self.num_provider_groups:
            raise ValueError(
                "`sparse_indexer_num_heads` must be divisible by `num_provider_groups`"
            )
        self.topk = _positive_int(topk, "sparse_config.topk")
        self.region_block_size = _positive_int(
            region_block_size, "sparse_config.region_block_size"
        )
        if apply_to_layer_types is None:
            apply_to_layer_types = ["full_attention"]
        apply_to_layer_types = _as_sequence(apply_to_layer_types)
        if apply_to_layer_types is None:
            raise ValueError("`sparse_config.apply_to_layer_types` must be a sequence")
        invalid = [kind for kind in apply_to_layer_types if kind not in _KINDS]
        if invalid:
            raise ValueError(f"Unsupported sparse layer types: {invalid}")
        self.apply_to_layer_types = list(apply_to_layer_types)
        self.compression_method = compression_method
        self.attention_impl = attention_impl

    def to_dict(self):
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
    def from_dict(cls, payload):
        if isinstance(payload, cls):
            return payload
        if not isinstance(payload, dict):
            raise TypeError("`sparse_config` must be a mapping or Step5SparseConfig")
        return cls(**payload)


class Step5TextConfig(PreTrainedConfig):
    """Configuration for the Step-5 text decoder."""

    model_type = "step5"
    base_model_prefix = "model"
    is_causal = True
    keys_to_ignore_at_inference = ["cache"]

    def __init__(
        self,
        vocab_size=128896,
        hidden_size=4096,
        intermediate_size=13824,
        num_hidden_layers=92,
        num_nextn_predict_layers=1,
        max_position_embeddings=_MISSING,
        max_seq_len=_MISSING,
        num_attention_heads=64,
        num_attention_groups=_MISSING,
        num_key_value_heads=_MISSING,
        head_dim=192,
        sliding_window=512,
        rms_norm_eps=1e-5,
        norm_dtype="float32",
        fp32_residual_connection=True,
        use_head_wise_attn_gate=True,
        use_moe=True,
        moe_num_experts=_MISSING,
        experts=_MISSING,
        moe_top_k=_MISSING,
        num_experts_per_tok=_MISSING,
        experts_per_token=_MISSING,
        moe_intermediate_size=1536,
        share_expert_dim=1536,
        share_expert_dims=_MISSING,
        moe_router_scaling_factor=3.0,
        moe_layer_list=_MISSING,
        moe_layers_enum=_MISSING,
        use_moe_router_bias=True,
        norm_expert_weight=True,
        need_fp32_gate=True,
        rope_theta=_MISSING,
        partial_rotary_factor=_MISSING,
        partial_rotary_factors=_MISSING,
        rope_scaling=None,
        rope_parameters=None,
        yarn_only_types=None,
        layer_types=_MISSING,
        swiglu_limits=_MISSING,
        swiglu_limits_shared=_MISSING,
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=_MISSING,
        pad_token_id=None,
        use_cache=True,
        zero_centered=True,
        moe_router_activation="sigmoid",
        initializer_range=0.02,
        attention_dropout=0.0,
        output_router_logits=False,
        attention_other_setting=None,
        att_impl_type="GQA",
        num_sliding_attention_heads=None,
        head_dim_full_attention=None,
        head_dim_sliding_attention=None,
        num_attention_groups_full_attention=None,
        num_attention_groups_sliding_attention=None,
        tp_size=None,
        tp_layout_version=None,
        expert_parallel_size=None,
        sparse_config=None,
        **kwargs,
    ):
        legacy_model_type = kwargs.pop("model_type", None)
        if legacy_model_type not in (None, "step5", "step4"):
            raise ValueError(f"Unsupported Step-5 model_type {legacy_model_type!r}")
        architectures = kwargs.pop("architectures", None)
        if architectures is not None:
            architectures = [
                "Step5" + name[len("Step4") :] if isinstance(name, str) and name.startswith("Step4") else name
                for name in architectures
            ]

        max_position_embeddings = self._resolve_alias(
            max_position_embeddings,
            "max_position_embeddings",
            max_seq_len,
            "max_seq_len",
            524288,
        )
        num_attention_groups = self._resolve_alias(
            num_attention_groups,
            "num_attention_groups",
            num_key_value_heads,
            "num_key_value_heads",
            4,
        )
        moe_num_experts = self._resolve_alias(
            moe_num_experts, "moe_num_experts", experts, "experts", 352
        )
        moe_top_k = self._resolve_many(
            (
                (moe_top_k, "moe_top_k"),
                (num_experts_per_tok, "num_experts_per_tok"),
                (experts_per_token, "experts_per_token"),
            ),
            8,
        )
        share_expert_dim = self._resolve_alias(
            share_expert_dim,
            "share_expert_dim",
            share_expert_dims,
            "share_expert_dims",
            1536,
        )

        vocab_size = _positive_int(vocab_size, "vocab_size")
        hidden_size = _positive_int(hidden_size, "hidden_size")
        intermediate_size = _positive_int(intermediate_size, "intermediate_size")
        num_hidden_layers = _positive_int(num_hidden_layers, "num_hidden_layers")
        num_nextn_predict_layers = _nonnegative_int(
            num_nextn_predict_layers, "num_nextn_predict_layers"
        )
        max_position_embeddings = _positive_int(
            max_position_embeddings, "max_position_embeddings"
        )
        num_attention_heads = _positive_int(
            num_attention_heads, "num_attention_heads"
        )
        num_attention_groups = _positive_int(
            num_attention_groups, "num_attention_groups"
        )
        head_dim = _positive_int(head_dim, "head_dim")
        sliding_window = _positive_int(sliding_window, "sliding_window")
        rms_norm_eps = _finite_number(rms_norm_eps, "rms_norm_eps", positive=True)
        moe_num_experts = _positive_int(moe_num_experts, "moe_num_experts")
        moe_top_k = _positive_int(moe_top_k, "moe_top_k")
        moe_intermediate_size = _positive_int(
            moe_intermediate_size, "moe_intermediate_size"
        )
        share_expert_dim = _positive_int(share_expert_dim, "share_expert_dim")
        moe_router_scaling_factor = _finite_number(
            moe_router_scaling_factor, "moe_router_scaling_factor", positive=True
        )
        initializer_range = _finite_number(
            initializer_range, "initializer_range", positive=True
        )
        attention_dropout = _finite_number(
            attention_dropout, "attention_dropout", nonnegative=True
        )
        if moe_top_k > moe_num_experts:
            raise ValueError("`moe_top_k` must be at most `moe_num_experts`")
        if num_attention_heads % num_attention_groups:
            raise ValueError(
                "`num_attention_heads` must be divisible by `num_attention_groups`"
            )
        if moe_router_activation not in ("sigmoid", "softmax"):
            raise ValueError(
                f"Unsupported `moe_router_activation` {moe_router_activation!r}"
            )
        fp32_residual_connection = _parse_bool(
            fp32_residual_connection, "fp32_residual_connection"
        )
        use_head_wise_attn_gate = _parse_bool(
            use_head_wise_attn_gate, "use_head_wise_attn_gate"
        )
        use_moe = _parse_bool(use_moe, "use_moe")
        use_moe_router_bias = _parse_bool(
            use_moe_router_bias, "use_moe_router_bias"
        )
        norm_expert_weight = _parse_bool(norm_expert_weight, "norm_expert_weight")
        need_fp32_gate = _parse_bool(need_fp32_gate, "need_fp32_gate")
        use_cache = _parse_bool(use_cache, "use_cache")
        zero_centered = _parse_bool(zero_centered, "zero_centered")
        tie_word_embeddings = _parse_bool(tie_word_embeddings, "tie_word_embeddings")

        total_layers = num_hidden_layers + num_nextn_predict_layers
        if layer_types is _MISSING or layer_types is None:
            layer_types = ["full_attention"] * total_layers
        else:
            layer_types = _as_sequence(layer_types)
            if layer_types is None:
                raise ValueError("`layer_types` must be a sequence of layer kinds")
            if len(layer_types) != total_layers:
                raise ValueError(
                    f"`layer_types` must have {total_layers} entries, got {len(layer_types)}"
                )
            invalid = [kind for kind in layer_types if kind not in _KINDS]
            if invalid:
                raise ValueError(f"Unsupported layer types: {invalid}")

        moe_layer_list, moe_layers_enum = self._normalize_moe_layers(
            moe_layer_list, moe_layers_enum, num_hidden_layers
        )

        if attention_other_setting is not None and not isinstance(
            attention_other_setting, dict
        ):
            raise ValueError("`attention_other_setting` must be a mapping or None")
        if attention_other_setting:
            allowed = {
                "attention_type",
                "num_attention_heads",
                "num_attention_groups",
                "num_key_value_heads",
                "head_dim",
                "true_head_dim",
            }
            unknown = set(attention_other_setting) - allowed
            if unknown:
                raise ValueError(
                    f"Unknown `attention_other_setting` fields: {sorted(unknown)}"
                )
            if attention_other_setting.get("attention_type", "sliding_attention") != "sliding_attention":
                raise ValueError("`attention_other_setting.attention_type` must be 'sliding_attention'")
            other_heads = _positive_int(
                attention_other_setting.get("num_attention_heads", num_attention_heads),
                "attention_other_setting.num_attention_heads",
            )
            other_groups = _positive_int(
                attention_other_setting.get(
                    "num_attention_groups",
                    attention_other_setting.get("num_key_value_heads", num_attention_groups),
                ),
                "attention_other_setting.num_attention_groups",
            )
            other_head_dim = _positive_int(
                attention_other_setting.get("head_dim", head_dim),
                "attention_other_setting.head_dim",
            )
            true_head_dim = _positive_int(
                attention_other_setting.get("true_head_dim", other_head_dim),
                "attention_other_setting.true_head_dim",
            )
            if true_head_dim != other_head_dim:
                raise ValueError("`attention_other_setting.true_head_dim` must match `head_dim`")
            if other_heads % other_groups:
                raise ValueError("Sliding attention heads must be divisible by attention groups")
            attention_other_setting = {
                "attention_type": "sliding_attention",
                "num_attention_heads": other_heads,
                "num_attention_groups": other_groups,
                "head_dim": other_head_dim,
            }
        else:
            attention_other_setting = None

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_nextn_predict_layers = num_nextn_predict_layers
        self.max_position_embeddings = max_position_embeddings
        self.max_seq_len = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_attention_groups = num_attention_groups
        self.num_key_value_heads = num_attention_groups
        self.head_dim = head_dim
        self.sliding_window = sliding_window
        self.rms_norm_eps = rms_norm_eps
        self.norm_dtype = norm_dtype
        self.fp32_residual_connection = fp32_residual_connection
        self.use_head_wise_attn_gate = use_head_wise_attn_gate
        self.use_moe = use_moe
        self.moe_num_experts = moe_num_experts
        self.experts = moe_num_experts
        self.moe_top_k = moe_top_k
        self.num_experts_per_tok = moe_top_k
        self.experts_per_token = moe_top_k
        self.moe_intermediate_size = moe_intermediate_size
        self.share_expert_dim = share_expert_dim
        self.share_expert_dims = share_expert_dim
        self.moe_router_scaling_factor = moe_router_scaling_factor
        self.moe_layer_list = moe_layer_list
        self.moe_layers_enum = moe_layers_enum
        self.use_moe_router_bias = use_moe_router_bias
        self.norm_expert_weight = norm_expert_weight
        self.need_fp32_gate = need_fp32_gate
        self.zero_centered = zero_centered
        self.use_cache = use_cache
        self.moe_router_activation = moe_router_activation
        self.initializer_range = initializer_range
        self.attention_dropout = attention_dropout
        self.output_router_logits = output_router_logits
        self.attention_other_setting = attention_other_setting
        self.att_impl_type = att_impl_type
        self.num_sliding_attention_heads = self._optional_positive_int(
            num_sliding_attention_heads, "num_sliding_attention_heads"
        )
        self.head_dim_full_attention = self._optional_positive_int(
            head_dim_full_attention, "head_dim_full_attention"
        )
        self.head_dim_sliding_attention = self._optional_positive_int(
            head_dim_sliding_attention, "head_dim_sliding_attention"
        )
        self.num_attention_groups_full_attention = self._optional_positive_int(
            num_attention_groups_full_attention,
            "num_attention_groups_full_attention",
        )
        self.num_attention_groups_sliding_attention = self._optional_positive_int(
            num_attention_groups_sliding_attention,
            "num_attention_groups_sliding_attention",
        )
        self.tp_size = self._optional_positive_int(tp_size, "tp_size")
        self.tp_layout_version = self._optional_nonnegative_int(
            tp_layout_version, "tp_layout_version"
        )
        self.expert_parallel_size = self._optional_positive_int(
            expert_parallel_size, "expert_parallel_size"
        )
        self.layer_types = None

        if sparse_config is None:
            default_heads = 16
            if default_heads % num_attention_groups:
                default_heads = num_attention_groups
            self.sparse_config = Step5SparseConfig(
                enabled=False,
                num_provider_groups=num_attention_groups,
                sparse_indexer_num_heads=default_heads,
            )
        else:
            self.sparse_config = Step5SparseConfig.from_dict(sparse_config)
        if self.sparse_config.enabled:
            for kind in dict.fromkeys(layer_types[:num_hidden_layers]):
                if kind not in self.sparse_config.apply_to_layer_types:
                    continue
                groups = self._geometry_for_kind(kind)["num_attention_groups"]
                if self.sparse_config.num_provider_groups != groups:
                    raise ValueError(
                        f"`sparse_config.num_provider_groups` must match the KV groups for {kind}"
                    )

        swiglu_limits = self._normalize_limits(
            swiglu_limits, "swiglu_limits", total_layers, default=7.0
        )
        swiglu_limits_shared = self._normalize_limits(
            swiglu_limits_shared, "swiglu_limits_shared", total_layers, default=7.0
        )
        self.swiglu_limits = swiglu_limits
        self.swiglu_limits_shared = swiglu_limits_shared

        eos_token_id = [1, 2] if eos_token_id is _MISSING else eos_token_id
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.tie_word_embeddings = tie_word_embeddings
        self.architectures = architectures

        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )
        self.model_type = "step5"
        self.layer_types = layer_types
        if architectures is not None:
            self.architectures = architectures

        self._configure_rope(
            layer_types=layer_types,
            rope_theta=rope_theta,
            partial_rotary_factor=partial_rotary_factor,
            partial_rotary_factors=partial_rotary_factors,
            rope_scaling=rope_scaling,
            rope_parameters=rope_parameters,
            yarn_only_types=yarn_only_types,
        )

    @staticmethod
    def _resolve_alias(primary, primary_name, secondary, secondary_name, default):
        if primary is _MISSING and secondary is _MISSING:
            return default
        if primary is _MISSING:
            return secondary
        if secondary is _MISSING:
            return primary
        if primary != secondary:
            raise ValueError(
                f"Conflicting aliases `{primary_name}={primary!r}` and "
                f"`{secondary_name}={secondary!r}`"
            )
        return primary

    @staticmethod
    def _resolve_many(candidates, default):
        present = [(value, name) for value, name in candidates if value is not _MISSING]
        if not present:
            return default
        first, first_name = present[0]
        for value, name in present[1:]:
            if value != first:
                raise ValueError(
                    f"Conflicting aliases `{first_name}={first!r}` and `{name}={value!r}`"
                )
        return first

    @staticmethod
    def _optional_positive_int(value, name):
        if value is None:
            return None
        return _positive_int(value, name)

    @staticmethod
    def _optional_nonnegative_int(value, name):
        if value is None:
            return None
        return _nonnegative_int(value, name)

    @staticmethod
    def _normalize_moe_layers(layer_list, layers_enum, num_hidden_layers):
        parsed_enum = None
        if layers_enum is not _MISSING and layers_enum is not None:
            if isinstance(layers_enum, str):
                text = layers_enum.strip()
                if text:
                    raw = [part.strip() for part in text.split(",")]
                    if any(not part for part in raw):
                        raise ValueError(f"`moe_layers_enum` has an empty entry: {layers_enum!r}")
                    try:
                        parsed_enum = [int(part, 10) for part in raw]
                    except ValueError as error:
                        raise ValueError(f"`moe_layers_enum` must contain integers: {layers_enum!r}") from error
                else:
                    parsed_enum = []
            else:
                values = _as_sequence(layers_enum)
                if values is None or any(not _is_int(item) for item in values):
                    raise ValueError("`moe_layers_enum` must be a comma-separated string or integer sequence")
                parsed_enum = list(values)
        parsed_list = None
        if layer_list is not _MISSING and layer_list is not None:
            values = _as_sequence(layer_list)
            if values is None or any(not _is_int(item) for item in values):
                raise ValueError("`moe_layer_list` must be an integer sequence")
            parsed_list = list(values)
        for name, values in (("moe_layer_list", parsed_list), ("moe_layers_enum", parsed_enum)):
            if values is None:
                continue
            if len(set(values)) != len(values):
                raise ValueError(f"`{name}` contains duplicate layer indices")
            for index in values:
                if index < 0 or index >= num_hidden_layers:
                    raise ValueError(
                        f"`{name}` index {index} is outside [0, {num_hidden_layers})"
                    )
        if parsed_list is not None and parsed_enum is not None and set(parsed_list) != set(parsed_enum):
            raise ValueError("`moe_layer_list` and `moe_layers_enum` must agree")
        resolved = parsed_list if parsed_list is not None else (sorted(parsed_enum) if parsed_enum is not None else [])
        enum_text = None
        if parsed_enum is not None:
            enum_text = ",".join(str(item) for item in sorted(parsed_enum))
        return sorted(resolved), enum_text

    @staticmethod
    def _normalize_limits(value, name, total_layers, default):
        def check(item, label):
            if item is None:
                return None
            return _finite_number(item, label, positive=True)

        if value is _MISSING:
            value = default
        values = _as_sequence(value)
        if values is None:
            return [check(value, name)] * total_layers
        if len(values) != total_layers:
            raise ValueError(f"`{name}` must have {total_layers} entries, got {len(values)}")
        return [check(item, f"{name}[{index}]") for index, item in enumerate(values)]

    def _geometry_for_kind(self, kind: str):
        heads = self.num_attention_heads
        groups = self.num_attention_groups
        head_dim = self.head_dim
        if kind == "sliding_attention" and self.attention_other_setting is not None:
            heads = self.attention_other_setting["num_attention_heads"]
            groups = self.attention_other_setting["num_attention_groups"]
            head_dim = self.attention_other_setting["head_dim"]
        if kind == "full_attention":
            if self.head_dim_full_attention is not None:
                head_dim = self.head_dim_full_attention
            if self.num_attention_groups_full_attention is not None:
                groups = self.num_attention_groups_full_attention
        if kind == "sliding_attention":
            if self.num_sliding_attention_heads is not None:
                heads = self.num_sliding_attention_heads
            if self.head_dim_sliding_attention is not None:
                head_dim = self.head_dim_sliding_attention
            if self.num_attention_groups_sliding_attention is not None:
                groups = self.num_attention_groups_sliding_attention
        if heads % groups:
            raise ValueError(f"Attention heads for {kind!r} must be divisible by groups")
        return {"num_attention_heads": heads, "num_attention_groups": groups, "head_dim": head_dim}

    def attention_geometry(self, layer_idx: int):
        return self._geometry_for_kind(self.layer_types[layer_idx])

    def _configure_rope(
        self,
        *,
        layer_types,
        rope_theta,
        partial_rotary_factor,
        partial_rotary_factors,
        rope_scaling,
        rope_parameters,
        yarn_only_types,
    ):
        kinds = []
        for kind in layer_types:
            if kind not in kinds:
                kinds.append(kind)
        if yarn_only_types is None:
            yarn_only_types = []
        else:
            yarn_only_types = _as_sequence(yarn_only_types)
            if yarn_only_types is None:
                raise ValueError("`yarn_only_types` must be a sequence of layer types")
            invalid = [kind for kind in yarn_only_types if kind not in _KINDS]
            if invalid:
                raise ValueError(f"Unknown `yarn_only_types` entries: {invalid}")
        self.yarn_only_types = list(yarn_only_types)

        total_layers = len(layer_types)
        theta_schedule = None
        if rope_theta is not _MISSING and rope_theta is not None:
            theta_schedule = _normalize_schedule(
                rope_theta,
                "rope_theta",
                total_layers,
                lambda value, label: _finite_number(value, label, positive=True),
            )
        factor_schedule = None
        singular = None
        if partial_rotary_factor is not _MISSING and partial_rotary_factor is not None:
            singular = _normalize_schedule(
                partial_rotary_factor,
                "partial_rotary_factor",
                total_layers,
                self._validate_partial_factor,
            )
        plural = None
        if partial_rotary_factors is not _MISSING and partial_rotary_factors is not None:
            plural = _normalize_schedule(
                partial_rotary_factors,
                "partial_rotary_factors",
                total_layers,
                self._validate_partial_factor,
            )
        if singular is not None and plural is not None and singular != plural:
            raise ValueError("`partial_rotary_factor` and `partial_rotary_factors` conflict")
        factor_schedule = singular if singular is not None else plural

        resolved_theta = {}
        resolved_factor = {}
        resolved_type = {}
        resolved_scaling = {}
        for kind in kinds:
            indices = [index for index, candidate in enumerate(layer_types) if candidate == kind]
            kind_thetas = {theta_schedule[index] for index in indices} if theta_schedule is not None else set()
            if len(kind_thetas) > 1:
                raise ValueError(f"`rope_theta` must agree within layer type {kind!r}")
            resolved_theta[kind] = next(iter(kind_thetas), None)
            kind_factors = {factor_schedule[index] for index in indices} if factor_schedule is not None else set()
            if len(kind_factors) > 1:
                raise ValueError(f"`partial_rotary_factors` must agree within layer type {kind!r}")
            resolved_factor[kind] = next(iter(kind_factors), None)
            resolved_type[kind] = "default"
            resolved_scaling[kind] = {}

        scaling_specs = []
        self._rope_scaling_fallback = None
        if rope_scaling is not None:
            scaling_specs.append(("rope_scaling", self._parse_rope_spec(rope_scaling, "rope_scaling")))
            if isinstance(rope_scaling, dict) and rope_scaling.get("rope_type") == "llama3":
                self._rope_scaling_fallback = dict(rope_scaling)
        if rope_parameters is not None:
            scaling_specs.append(("rope_parameters", self._parse_rope_spec(rope_parameters, "rope_parameters")))
            if isinstance(rope_parameters, dict) and rope_parameters.get("rope_type") == "llama3":
                self._rope_scaling_fallback = dict(rope_parameters)
        if len(scaling_specs) == 2:
            raise ValueError("Provide either `rope_scaling` or `rope_parameters`, not both")

        for source_name, (is_nested, parsed) in scaling_specs:
            for kind in kinds:
                raw = parsed.get(kind) if is_nested else parsed
                if raw is None:
                    if is_nested:
                        raise ValueError(
                            f"`{source_name}` must cover layer type {kind!r}"
                        )
                    continue
                if not isinstance(raw, dict):
                    raise ValueError(f"`{source_name}` for {kind!r} must be a mapping")
                raw = dict(raw)
                rope_type = raw.pop("rope_type", None)
                legacy_type = raw.pop("type", None)
                if rope_type is not None and legacy_type is not None and rope_type != legacy_type:
                    raise ValueError("Conflicting `rope_type` and `type`")
                rope_type = rope_type if rope_type is not None else (legacy_type or "default")
                if rope_type not in _ROPE_TYPES:
                    raise ValueError(f"Unknown RoPE type {rope_type!r}")
                restricted_to_default = False
                if rope_type == "llama3" and self.yarn_only_types and kind not in self.yarn_only_types:
                    rope_type = "default"
                    restricted_to_default = True
                if resolved_type[kind] != "default" and rope_type != "default" and resolved_type[kind] != rope_type:
                    raise ValueError(f"Conflicting RoPE types for {kind!r}")
                if rope_type != "default":
                    resolved_type[kind] = rope_type

                explicit_theta = raw.pop("rope_theta", None)
                if explicit_theta is not None:
                    explicit_theta = self._resolve_kind_theta(
                        explicit_theta, kind, layer_types, f"{source_name}.rope_theta"
                    )
                    if resolved_theta[kind] is None:
                        resolved_theta[kind] = explicit_theta
                    elif explicit_theta != resolved_theta[kind]:
                        raise ValueError(
                            f"Conflicting RoPE theta for {kind!r}: "
                            f"{resolved_theta[kind]!r} vs {explicit_theta!r}"
                        )
                explicit_factor = raw.pop("partial_rotary_factor", None)
                if explicit_factor is not None:
                    explicit_factor = self._validate_partial_factor(
                        explicit_factor, f"{source_name}.partial_rotary_factor"
                    )
                    if resolved_factor[kind] is None:
                        resolved_factor[kind] = explicit_factor
                    elif explicit_factor != resolved_factor[kind]:
                        raise ValueError(
                            f"Conflicting partial rotary factor for {kind!r}"
                        )
                explicit_head_dim = raw.pop("head_dim", None)
                if explicit_head_dim is not None:
                    explicit_head_dim = _positive_int(
                        explicit_head_dim, f"{source_name}.head_dim"
                    )
                    geometry = self._geometry_for_kind(kind)
                    if explicit_head_dim != geometry["head_dim"]:
                        raise ValueError(
                            f"Conflicting head_dim for {kind!r}: "
                            f"{geometry['head_dim']} vs {explicit_head_dim}"
                        )
                if rope_type == "default":
                    if raw and not restricted_to_default:
                        raise ValueError(
                            f"Unsupported default RoPE fields in {source_name}: {sorted(raw)}"
                        )
                    continue
                allowed = {
                    "factor",
                    "original_max_position_embeddings",
                    "low_freq_factor",
                    "high_freq_factor",
                }
                unknown = set(raw) - allowed
                if unknown:
                    raise ValueError(
                        f"Unknown fields for RoPE type {rope_type!r}: {sorted(unknown)}"
                    )
                if rope_type == "llama3":
                    required = {
                        "factor",
                        "original_max_position_embeddings",
                        "low_freq_factor",
                        "high_freq_factor",
                    }
                    missing = required - set(raw)
                    if missing:
                        raise ValueError(
                            f"Incomplete llama3 RoPE parameters: missing {sorted(missing)}"
                        )
                validated = self._validate_llama3_fields(raw, source_name)
                resolved_scaling[kind].update(validated)

        for kind in kinds:
            if resolved_theta[kind] is None:
                resolved_theta[kind] = 10000.0
            if resolved_factor[kind] is None:
                resolved_factor[kind] = 1.0
            geometry = self._geometry_for_kind(kind)
            width = 2 * math.floor(
                round(geometry["head_dim"] * resolved_factor[kind]) / 2
            )
            if width <= 0:
                raise ValueError(
                    f"Rotary width for {kind!r} must be positive and even, got {width}"
                )
            if width > geometry["head_dim"]:
                raise ValueError(f"Rotary width for {kind!r} exceeds head_dim")

        rope_parameters_out = {}
        for kind in kinds:
            geometry = self._geometry_for_kind(kind)
            params = {
                "rope_type": resolved_type[kind],
                "rope_theta": resolved_theta[kind],
                "partial_rotary_factor": resolved_factor[kind],
                "head_dim": geometry["head_dim"],
            }
            params.update(resolved_scaling[kind])
            if params["rope_type"] == "llama3":
                params.setdefault("factor", 1.0)
                params.setdefault(
                    "original_max_position_embeddings", self.max_position_embeddings
                )
                params.setdefault("low_freq_factor", 1.0)
                params.setdefault("high_freq_factor", 32.0)
            rope_parameters_out[kind] = params

        self.rope_parameters = rope_parameters_out
        self.rope_theta = [
            rope_parameters_out[kind]["rope_theta"] for kind in layer_types
        ]
        self.partial_rotary_factors = [
            rope_parameters_out[kind]["partial_rotary_factor"] for kind in layer_types
        ]

    @staticmethod
    def _validate_partial_factor(value, label):
        value = _finite_number(value, label)
        if not 0 < value <= 1:
            raise ValueError(f"`{label}` must be in (0, 1], got {value!r}")
        return value

    def _resolve_kind_theta(self, value, kind, layer_types, label):
        count = sum(1 for item in layer_types if item == kind)
        values = _as_sequence(value)
        if values is None:
            return _finite_number(value, label, positive=True)
        if len(values) == len(layer_types):
            selected = [
                values[index]
                for index, candidate in enumerate(layer_types)
                if candidate == kind
            ]
        elif len(values) in (1, count):
            selected = list(values)
        else:
            raise ValueError(
                f"`{label}` for {kind!r} must have 1, {count}, or "
                f"{len(layer_types)} entries, got {len(values)}"
            )
        normalized = [
            _finite_number(item, f"{label}[{index}]", positive=True)
            for index, item in enumerate(selected)
        ]
        if len(set(normalized)) > 1:
            raise ValueError(f"`{label}` must agree within layer type {kind!r}")
        return normalized[0]

    @staticmethod
    def _parse_rope_spec(spec, label: str):
        if not isinstance(spec, dict):
            raise ValueError(f"`{label}` must be a mapping")
        spec = dict(spec)
        if not spec:
            return False, {}
        if any(key in _KINDS for key in spec):
            if not all(key in _KINDS for key in spec):
                raise ValueError(f"Mixed layer-type keys in `{label}`")
            parsed = {}
            for kind, value in spec.items():
                if value is None:
                    parsed[kind] = {}
                elif isinstance(value, dict):
                    parsed[kind] = dict(value)
                else:
                    raise ValueError(f"`{label}[{kind!r}]` must be a mapping")
            return True, parsed
        return False, spec

    @staticmethod
    def _validate_llama3_fields(raw, source_name):
        out = {}
        if "factor" in raw:
            out["factor"] = _finite_number(
                raw["factor"], f"{source_name}.factor", positive=True
            )
        if "original_max_position_embeddings" in raw:
            out["original_max_position_embeddings"] = _positive_int(
                raw["original_max_position_embeddings"],
                f"{source_name}.original_max_position_embeddings",
            )
        for key in ("low_freq_factor", "high_freq_factor"):
            if key in raw:
                out[key] = _finite_number(
                    raw[key], f"{source_name}.{key}", positive=True
                )
        return out

    @property
    def vocab(self):
        return self.vocab_size

    @property
    def layers_hidden(self):
        return self.num_hidden_layers

    @property
    def attention_heads(self):
        return self.num_attention_heads

    @property
    def key_value_heads(self):
        return self.num_attention_groups

    @property
    def moe_layers(self):
        if not self.use_moe:
            return []
        return list(self.moe_layer_list)

    def validate_layer_type(self):
        layer_types = getattr(self, "layer_types", None)
        if layer_types is None:
            return
        invalid = [kind for kind in layer_types if kind not in _KINDS]
        if invalid:
            raise ValueError(
                f"`layer_types` entries must be in {sorted(_KINDS)}, got {layer_types}"
            )
        valid_lengths = {
            self.num_hidden_layers,
            self.num_hidden_layers + self.num_nextn_predict_layers,
        }
        if len(layer_types) not in valid_lengths:
            raise ValueError(
                f"`layer_types` must have {self.num_hidden_layers} or "
                f"{self.num_hidden_layers + self.num_nextn_predict_layers} entries, "
                f"got {len(layer_types)}"
            )

    def validate(self):
        self.validate_layer_type()

    def to_dict(self):
        output = super().to_dict()
        output.pop("rope_parameters", None)
        output["model_type"] = "step5"
        output["layer_types"] = list(self.layer_types)
        output["rope_theta"] = list(self.rope_theta)
        output["partial_rotary_factors"] = list(self.partial_rotary_factors)
        output["swiglu_limits"] = list(self.swiglu_limits)
        output["swiglu_limits_shared"] = list(self.swiglu_limits_shared)
        output["moe_layer_list"] = list(self.moe_layer_list)
        output["sparse_config"] = self.sparse_config.to_dict()
        output["moe_layers_enum"] = self.moe_layers_enum
        output["num_experts_per_tok"] = self.moe_top_k
        output["experts"] = self.moe_num_experts
        output["num_key_value_heads"] = self.num_attention_groups
        output["max_seq_len"] = self.max_position_embeddings
        rope_scaling = None
        for params in self.rope_parameters.values():
            if params["rope_type"] != "default":
                rope_scaling = {
                    "rope_type": params["rope_type"],
                    "factor": params.get("factor", 1.0),
                    "original_max_position_embeddings": params.get(
                        "original_max_position_embeddings",
                        self.max_position_embeddings,
                    ),
                    "low_freq_factor": params.get("low_freq_factor", 1.0),
                    "high_freq_factor": params.get("high_freq_factor", 32.0),
                    "rope_theta": list(self.rope_theta),
                }
                break
        if rope_scaling is None and self._rope_scaling_fallback is not None:
            rope_scaling = dict(self._rope_scaling_fallback)
            rope_scaling["rope_theta"] = list(self.rope_theta)
        if rope_scaling is None:
            rope_scaling = {
                "rope_type": "default",
                "rope_theta": list(self.rope_theta),
            }
        output["rope_scaling"] = rope_scaling
        output.pop("_rope_scaling_fallback", None)
        output.pop("partial_rotary_factor", None)
        return output


class Step5VisionConfig(PreTrainedConfig):
    """Configuration for the Step-5 perception encoder."""

    model_type = "perception_encoder"
    base_model_prefix = "vision_model"

    def __init__(
        self,
        width=1536,
        layers=47,
        heads=16,
        num_channels=3,
        image_size=728,
        patch_size=14,
        mlp_ratio=8960 / 1536,
        hidden_act="quick_gelu",
        layer_norm_eps=1e-5,
        use_cls_token=_MISSING,
        ues_cls_token=_MISSING,
        use_ln_pre=True,
        use_ln_post=False,
        use_abs_posemb=True,
        use_rope2d=True,
        rope_theta=10000,
        rope_theta_rescale_factor=1.0,
        rope_freqs_for="lang",
        ls_init_value=0.1,
        pool_type="none",
        output_dim=None,
        **kwargs,
    ):
        kwargs.pop("model_type", None)
        width = _positive_int(width, "width")
        layers = _positive_int(layers, "layers")
        heads = _positive_int(heads, "heads")
        num_channels = _positive_int(num_channels, "num_channels")
        image_size = _positive_int(image_size, "image_size")
        patch_size = _positive_int(patch_size, "patch_size")
        if width % heads:
            raise ValueError("`width` must be divisible by `heads`")
        if image_size % patch_size:
            raise ValueError("`image_size` must be divisible by `patch_size`")
        mlp_ratio = _finite_number(mlp_ratio, "mlp_ratio", positive=True)
        layer_norm_eps = _finite_number(layer_norm_eps, "layer_norm_eps", positive=True)
        rope_theta = _finite_number(rope_theta, "rope_theta", positive=True)
        rope_theta_rescale_factor = _finite_number(
            rope_theta_rescale_factor, "rope_theta_rescale_factor", positive=True
        )
        if hidden_act != "quick_gelu":
            raise ValueError(f"Unsupported `hidden_act`: {hidden_act!r}")
        if rope_freqs_for != "lang":
            raise ValueError(f"Unsupported `rope_freqs_for`: {rope_freqs_for!r}")
        if pool_type != "none":
            raise ValueError(f"Unsupported `pool_type`: {pool_type!r}")
        output_dim = self._optional_positive_int(output_dim, "output_dim")

        use_cls_token = self._resolve_bool_alias(
            use_cls_token, "use_cls_token", ues_cls_token, "ues_cls_token", False
        )
        use_ln_pre = _parse_bool(use_ln_pre, "use_ln_pre")
        use_ln_post = _parse_bool(use_ln_post, "use_ln_post")
        use_abs_posemb = _parse_bool(use_abs_posemb, "use_abs_posemb")
        use_rope2d = _parse_bool(use_rope2d, "use_rope2d")
        if use_rope2d and (width // heads) % 4:
            raise ValueError("2D RoPE requires head width divisible by four")
        if ls_init_value is not None:
            ls_init_value = _finite_number(ls_init_value, "ls_init_value", positive=True)

        self.width = width
        self.layers = layers
        self.heads = heads
        self.num_channels = num_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.mlp_ratio = mlp_ratio
        self.hidden_act = hidden_act
        self.layer_norm_eps = layer_norm_eps
        self.use_cls_token = use_cls_token
        self.ues_cls_token = use_cls_token
        self.use_ln_pre = use_ln_pre
        self.use_ln_post = use_ln_post
        self.use_abs_posemb = use_abs_posemb
        self.use_rope2d = use_rope2d
        self.rope_theta = rope_theta
        self.rope_theta_rescale_factor = rope_theta_rescale_factor
        self.rope_freqs_for = rope_freqs_for
        self.ls_init_value = ls_init_value
        self.pool_type = pool_type
        self.output_dim = output_dim
        super().__init__(**kwargs)
        self.model_type = "perception_encoder"

    @staticmethod
    def _optional_positive_int(value, name):
        if value is None:
            return None
        return _positive_int(value, name)

    @staticmethod
    def _resolve_bool_alias(primary, primary_name, secondary, secondary_name, default):
        if primary is _MISSING and secondary is _MISSING:
            return default
        if primary is _MISSING:
            return _parse_bool(secondary, secondary_name)
        if secondary is _MISSING:
            return _parse_bool(primary, primary_name)
        left = _parse_bool(primary, primary_name)
        right = _parse_bool(secondary, secondary_name)
        if left != right:
            raise ValueError(
                f"Conflicting aliases `{primary_name}={primary!r}` and "
                f"`{secondary_name}={secondary!r}`"
            )
        return left

    def to_dict(self):
        output = super().to_dict()
        output["model_type"] = "perception_encoder"
        output["ues_cls_token"] = self.use_cls_token
        return output


class Step5Config(PreTrainedConfig):
    """Configuration for the Step-5 vision-language model."""

    model_type = "step5_vl"
    base_model_prefix = "model"
    sub_configs = {
        "text_config": Step5TextConfig,
        "vision_config": Step5VisionConfig,
    }

    def __init__(
        self,
        text_config=None,
        vision_config=None,
        projector_bias=False,
        image_token_id=128001,
        image_token_len=169,
        patch_token_len=81,
        understand_projector_stride=2,
        use_im_start_end=True,
        im_start_token="<im_start>",
        im_end_token="<im_end>",
        im_patch_token="<im_patch>",
        vision_select_layer=-1,
        tie_word_embeddings=False,
        bos_token_id=_MISSING,
        eos_token_id=_MISSING,
        pad_token_id=_MISSING,
        expert_parallel_size=None,
        **kwargs,
    ):
        legacy_model_type = kwargs.pop("model_type", None)
        if legacy_model_type not in (None, "step5_vl", "step4_vl"):
            raise ValueError(f"Unsupported Step-5 VL model_type {legacy_model_type!r}")
        architectures = kwargs.pop("architectures", None)
        if architectures is not None:
            normalized_architectures = []
            for name in architectures:
                if isinstance(name, str) and name.startswith("Step4VL"):
                    name = "Step5" + name[len("Step4VL") :]
                elif isinstance(name, str) and name.startswith("Step4"):
                    name = "Step5" + name[len("Step4") :]
                normalized_architectures.append(name)
            architectures = normalized_architectures

        if text_config is None:
            text_config = Step5TextConfig()
        elif isinstance(text_config, dict):
            text_config = Step5TextConfig(**text_config)
        elif not isinstance(text_config, Step5TextConfig):
            raise TypeError("`text_config` must be a mapping or Step5TextConfig")
        if vision_config is None:
            vision_config = Step5VisionConfig()
        elif isinstance(vision_config, dict):
            vision_config = Step5VisionConfig(**vision_config)
        elif not isinstance(vision_config, Step5VisionConfig):
            raise TypeError("`vision_config` must be a mapping or Step5VisionConfig")

        projector_bias = _parse_bool(projector_bias, "projector_bias")
        use_im_start_end = _parse_bool(use_im_start_end, "use_im_start_end")
        tie_word_embeddings = _parse_bool(tie_word_embeddings, "tie_word_embeddings")
        image_token_id = _nonnegative_int(image_token_id, "image_token_id")
        image_token_len = _positive_int(image_token_len, "image_token_len")
        patch_token_len = _positive_int(patch_token_len, "patch_token_len")
        understand_projector_stride = _positive_int(
            understand_projector_stride, "understand_projector_stride"
        )
        if not _is_int(vision_select_layer) or vision_select_layer != -1:
            raise ValueError("Step-5 vision selection supports only `vision_select_layer=-1`")
        for name, marker in (
            ("im_start_token", im_start_token),
            ("im_end_token", im_end_token),
            ("im_patch_token", im_patch_token),
        ):
            if not isinstance(marker, str) or not marker:
                raise ValueError(f"`{name}` must be a nonempty string")

        self.text_config = text_config
        self.vision_config = vision_config
        self.projector_bias = projector_bias
        self.image_token_id = image_token_id
        self.image_token_len = image_token_len
        self.patch_token_len = patch_token_len
        self.understand_projector_stride = understand_projector_stride
        self.use_im_start_end = use_im_start_end
        self.im_start_token = im_start_token
        self.im_end_token = im_end_token
        self.im_patch_token = im_patch_token
        self.vision_select_layer = vision_select_layer
        self.tie_word_embeddings = tie_word_embeddings
        bos_token_id = (
            text_config.bos_token_id if bos_token_id is _MISSING else bos_token_id
        )
        eos_token_id = (
            text_config.eos_token_id if eos_token_id is _MISSING else eos_token_id
        )
        pad_token_id = (
            text_config.pad_token_id if pad_token_id is _MISSING else pad_token_id
        )
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.expert_parallel_size = expert_parallel_size
        self.architectures = architectures
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs,
        )
        self.model_type = "step5_vl"
        if architectures is not None:
            self.architectures = architectures

    def to_dict(self):
        output = super().to_dict()
        output["model_type"] = "step5_vl"
        output["text_config"] = self.text_config.to_dict()
        output["vision_config"] = self.vision_config.to_dict()
        return output


__all__ = [
    "Step5Config",
    "Step5SparseConfig",
    "Step5TextConfig",
    "Step5VisionConfig",
]
