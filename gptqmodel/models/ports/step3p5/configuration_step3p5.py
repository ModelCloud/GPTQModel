# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections.abc import Sequence

from gptqmodel_torch.inkling_sliding import SlidingAttentionConfig

from ..runtime import PreTrainedConfig


_MISSING = object()
_KINDS = ("full_attention", "sliding_attention")
_ROPE_TYPES = {"default", "linear", "dynamic", "yarn", "longrope", "proportional", "llama3"}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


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


def _schedule_values(value, name: str, lengths: set[int], *, scalar_validator=None, item_validator=None):
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        values = list(value)
        if len(values) not in lengths:
            expected = " or ".join(str(length) for length in sorted(lengths))
            raise ValueError(f"`{name}` must have {expected} entries, got {len(values)}")
        if item_validator is not None:
            values = [item_validator(item) for item in values]
        return values
    if scalar_validator is not None:
        return scalar_validator(value)
    if item_validator is not None:
        return item_validator(value)
    return value


def _value_at(schedule, index: int):
    if isinstance(schedule, list):
        return schedule[index]
    return schedule


def _normalize_schedule_lookup(schedule, length: int):
    if isinstance(schedule, list):
        return list(schedule)
    return [schedule] * length


class Step3p5Config(PreTrainedConfig):
    """Configuration for the Step-3.5-Flash text decoder.

    The boundary accepts the released per-layer schedules and legacy
    ``rope_scaling`` spelling, validates alias conflicts, and exposes one
    normalized per-kind ``rope_parameters`` mapping to modeling code.
    """

    model_type = "step3p5"
    base_model_prefix = "model"
    is_causal = True
    keys_to_ignore_at_inference = ["cache"]
    ignore_keys_at_rope_validation = {"head_dim"}

    def __init__(
        self,
        vocab_size=128815,
        hidden_size=4096,
        intermediate_size=11264,
        num_hidden_layers=45,
        num_nextn_predict_layers=0,
        max_position_embeddings=_MISSING,
        max_seq_len=_MISSING,
        num_attention_heads=64,
        num_attention_groups=_MISSING,
        num_key_value_heads=_MISSING,
        head_dim=128,
        attention_other_setting=None,
        layer_types=None,
        sliding_window=None,
        moe_num_experts=_MISSING,
        experts=_MISSING,
        moe_top_k=_MISSING,
        experts_per_token=_MISSING,
        moe_intermediate_size=1280,
        share_expert_dim=_MISSING,
        share_expert_dims=_MISSING,
        moe_router_activation="sigmoid",
        moe_router_scaling_factor=1.0,
        pad_token_id=None,
        bos_token_id=None,
        eos_token_id=None,
        rope_theta=_MISSING,
        partial_rotary_factor=_MISSING,
        partial_rotary_factors=_MISSING,
        rope_scaling=None,
        rope_parameters=None,
        yarn_only_types=None,
        use_cache=True,
        use_moe=True,
        use_qk_norm=True,
        use_head_wise_attn_gate=True,
        use_moe_router_bias=True,
        need_fp32_gate=True,
        norm_expert_weight=True,
        zero_centered=True,
        sink=False,
        tie_word_embeddings=False,
        moe_layer_offset=0,
        moe_every_n_layer=1,
        moe_layers_enum=None,
        swiglu_limits=0.0,
        swiglu_limits_shared=0.0,
        use_rope_layers=None,
        rms_norm_eps=1e-5,
        initializer_range=0.02,
        attention_dropout=0.0,
        output_router_logits=False,
        **kwargs,
    ):
        # Alias pairs: reject conflicting values and keep both spellings live.
        max_position_embeddings = self._resolve_alias(
            max_position_embeddings, "max_position_embeddings",
            max_seq_len, "max_seq_len",
            128000,
        )
        num_attention_groups = self._resolve_alias(
            num_attention_groups, "num_attention_groups",
            num_key_value_heads, "num_key_value_heads",
            8,
        )
        moe_num_experts = self._resolve_alias(
            moe_num_experts, "moe_num_experts",
            experts, "experts",
            288,
        )
        moe_top_k = self._resolve_alias(
            moe_top_k, "moe_top_k",
            experts_per_token, "experts_per_token",
            8,
        )
        share_expert_dim = self._resolve_alias(
            share_expert_dim, "share_expert_dim",
            share_expert_dims, "share_expert_dims",
            1280,
        )

        vocab_size = _positive_int(vocab_size, "vocab_size")
        hidden_size = _positive_int(hidden_size, "hidden_size")
        intermediate_size = _positive_int(intermediate_size, "intermediate_size")
        num_hidden_layers = _positive_int(num_hidden_layers, "num_hidden_layers")
        num_nextn_predict_layers = _nonnegative_int(
            num_nextn_predict_layers, "num_nextn_predict_layers"
        )
        max_position_embeddings = _positive_int(max_position_embeddings, "max_position_embeddings")
        num_attention_heads = _positive_int(num_attention_heads, "num_attention_heads")
        num_attention_groups = _positive_int(num_attention_groups, "num_attention_groups")
        head_dim = _positive_int(head_dim, "head_dim")
        moe_num_experts = _positive_int(moe_num_experts, "moe_num_experts")
        moe_top_k = _positive_int(moe_top_k, "moe_top_k")
        moe_intermediate_size = _positive_int(moe_intermediate_size, "moe_intermediate_size")
        share_expert_dim = _positive_int(share_expert_dim, "share_expert_dim")
        moe_layer_offset = _nonnegative_int(moe_layer_offset, "moe_layer_offset")
        moe_every_n_layer = _positive_int(moe_every_n_layer, "moe_every_n_layer")
        rms_norm_eps = _finite_number(rms_norm_eps, "rms_norm_eps", positive=True)
        initializer_range = _finite_number(initializer_range, "initializer_range", positive=True)
        attention_dropout = _finite_number(attention_dropout, "attention_dropout", nonnegative=True)
        moe_router_scaling_factor = _finite_number(
            moe_router_scaling_factor, "moe_router_scaling_factor", positive=True
        )

        if moe_top_k > moe_num_experts:
            raise ValueError(
                f"`moe_top_k` must be at most `moe_num_experts`, got {moe_top_k} > {moe_num_experts}"
            )
        if num_attention_heads % num_attention_groups != 0:
            raise ValueError(
                "`num_attention_heads` must be divisible by `num_attention_groups`, got "
                f"{num_attention_heads} and {num_attention_groups}"
            )
        if moe_router_activation not in ("sigmoid", "softmax"):
            raise ValueError(
                f"Unsupported `moe_router_activation` {moe_router_activation!r}; expected 'sigmoid' or 'softmax'"
            )

        total_layers = num_hidden_layers + num_nextn_predict_layers
        schedule_lengths = {num_hidden_layers, total_layers}

        if layer_types is not None:
            layer_types = list(layer_types)
            if len(layer_types) not in schedule_lengths:
                raise ValueError(
                    f"`layer_types` must have {num_hidden_layers} or {total_layers} entries, got {len(layer_types)}"
                )
            invalid = [kind for kind in layer_types if kind not in _KINDS]
            if invalid:
                raise ValueError(f"Unsupported layer type(s) in `layer_types`: {invalid}")
            layer_types = list(layer_types)

        if sliding_window is not None:
            sliding_window = _positive_int(sliding_window, "sliding_window")
        # A sliding layer requires a positive window at model construction time;
        # keep the configuration object constructible for inspection/round trips.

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
        # Defer the L+M-aware schedule until after the base config's strict
        # validator runs; the base validator assumes exactly L entries.
        self.layer_types = None
        self.sliding_window = sliding_window
        self.moe_num_experts = moe_num_experts
        self.experts = moe_num_experts
        self.moe_top_k = moe_top_k
        self.experts_per_token = moe_top_k
        self.moe_intermediate_size = moe_intermediate_size
        self.share_expert_dim = share_expert_dim
        self.share_expert_dims = share_expert_dim
        self.moe_router_activation = moe_router_activation
        self.moe_router_scaling_factor = moe_router_scaling_factor
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.use_cache = use_cache
        self.use_moe = use_moe
        self.use_qk_norm = use_qk_norm
        self.use_head_wise_attn_gate = use_head_wise_attn_gate
        self.use_moe_router_bias = use_moe_router_bias
        self.need_fp32_gate = need_fp32_gate
        self.norm_expert_weight = norm_expert_weight
        self.zero_centered = zero_centered
        self.sink = sink
        self.tie_word_embeddings = tie_word_embeddings
        self.moe_layer_offset = moe_layer_offset
        self.moe_every_n_layer = moe_every_n_layer
        self.rms_norm_eps = rms_norm_eps
        self.initializer_range = initializer_range
        self.attention_dropout = attention_dropout
        self.output_router_logits = output_router_logits

        # Normalize attention settings for full and sliding layers.
        self.attention_other_setting = self._normalize_attention_other_setting(
            attention_other_setting,
            num_attention_heads=num_attention_heads,
            num_attention_groups=num_attention_groups,
            head_dim=head_dim,
        )

        # Normalize the MoE layer schedule.
        self.moe_layers_enum = self._normalize_moe_layers_enum(
            moe_layers_enum, num_hidden_layers
        )

        # Validate schedules and limits.
        self.swiglu_limits = self._normalize_nonnegative_schedule(
            swiglu_limits, "swiglu_limits", schedule_lengths
        )
        self.swiglu_limits_shared = self._normalize_nonnegative_schedule(
            swiglu_limits_shared, "swiglu_limits_shared", schedule_lengths
        )
        self.use_rope_layers = self._normalize_use_rope_layers(
            use_rope_layers, schedule_lengths
        )

        # Derived property spellings are accepted in serialized input for
        # compatibility but are not stored as independent state.
        for alias in (
            "vocab",
            "layers_hidden",
            "attention_heads",
            "key_value_heads",
            "moe_layers",
            "sliding_attention_heads",
            "sliding_attention_key_value_heads",
            "sliding_attention_head_dim",
        ):
            kwargs.pop(alias, None)

        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs,
        )

        self.layer_types = layer_types

        # Normalize rotary fields into per-kind rope_parameters after the
        # framework config base has finished its common initialization.
        self._configure_rope(
            layer_types=layer_types,
            num_hidden_layers=num_hidden_layers,
            num_nextn_predict_layers=num_nextn_predict_layers,
            head_dim=head_dim,
            attention_other_setting=self.attention_other_setting,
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
                f"Conflicting aliases `{primary_name}={primary!r}` and `{secondary_name}={secondary!r}`"
            )
        return primary

    def _normalize_attention_other_setting(
        self, setting, *, num_attention_heads, num_attention_groups, head_dim
    ):
        if setting is None:
            setting = {}
        if not isinstance(setting, dict):
            raise ValueError("`attention_other_setting` must be a dict or None")
        allowed = {
            "attention_type",
            "num_attention_heads",
            "num_attention_groups",
            "num_key_value_heads",
            "head_dim",
            "true_head_dim",
        }
        unknown = set(setting) - allowed
        if unknown:
            raise ValueError(f"Unknown `attention_other_setting` fields: {sorted(unknown)}")
        if setting.get("attention_type", "sliding_attention") != "sliding_attention":
            raise ValueError("`attention_other_setting.attention_type` must be 'sliding_attention'")

        heads = setting.get("num_attention_heads", num_attention_heads)
        groups = setting.get("num_attention_groups", _MISSING)
        kv_heads = setting.get("num_key_value_heads", _MISSING)
        if groups is _MISSING and kv_heads is _MISSING:
            groups = num_attention_groups
        elif groups is _MISSING:
            groups = kv_heads
        elif kv_heads is not _MISSING and groups != kv_heads:
            raise ValueError(
                "Conflicting `attention_other_setting` aliases "
                f"`num_attention_groups={groups!r}` and `num_key_value_heads={kv_heads!r}`"
            )
        other_head_dim = setting.get("head_dim", head_dim)

        heads = _positive_int(heads, "attention_other_setting.num_attention_heads")
        groups = _positive_int(groups, "attention_other_setting.num_attention_groups")
        other_head_dim = _positive_int(other_head_dim, "attention_other_setting.head_dim")
        true_head_dim = _positive_int(
            setting.get("true_head_dim", other_head_dim), "attention_other_setting.true_head_dim"
        )
        if true_head_dim != other_head_dim:
            raise ValueError("`attention_other_setting.true_head_dim` must match its `head_dim`")
        if heads % groups != 0:
            raise ValueError(
                "Sliding attention heads must be divisible by attention groups, got "
                f"{heads} and {groups}"
            )
        return {
            "num_attention_heads": heads,
            "num_attention_groups": groups,
            "head_dim": other_head_dim,
        }

    def _normalize_moe_layers_enum(self, value, num_hidden_layers: int):
        if value is None:
            return None
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return []
            raw = [part.strip() for part in text.split(",")]
            if any(part == "" for part in raw):
                raise ValueError(f"`moe_layers_enum` has an empty entry: {value!r}")
            try:
                entries = [int(part, 10) for part in raw]
            except ValueError as error:
                raise ValueError(f"`moe_layers_enum` must contain integers: {value!r}") from error
            return self._validate_moe_indices(entries, num_hidden_layers)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            entries = list(value)
            for entry in entries:
                if not _is_int(entry):
                    raise ValueError(f"`moe_layers_enum` entries must be integers, got {entry!r}")
            return self._validate_moe_indices(entries, num_hidden_layers)
        raise ValueError(
            "`moe_layers_enum` must be a comma-separated string, an integer sequence, or None"
        )

    @staticmethod
    def _validate_moe_indices(entries: list[int], num_hidden_layers: int):
        if len(set(entries)) != len(entries):
            raise ValueError(f"`moe_layers_enum` contains duplicate indices: {entries!r}")
        for entry in entries:
            if entry < 0 or entry >= num_hidden_layers:
                raise ValueError(
                    f"`moe_layers_enum` index {entry} is out of range [0, {num_hidden_layers})"
                )
        return sorted(entries)

    @staticmethod
    def _normalize_nonnegative_schedule(value, name: str, lengths: set[int]):
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            values = list(value)
            if len(values) not in lengths:
                expected = " or ".join(str(length) for length in sorted(lengths))
                raise ValueError(f"`{name}` must have {expected} entries, got {len(values)}")
            return [
                _finite_number(item, f"{name}[{index}]", nonnegative=True)
                for index, item in enumerate(values)
            ]
        return _finite_number(value, name, nonnegative=True)

    def _normalize_use_rope_layers(self, value, lengths: set[int]):
        if value is None:
            return []
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            values = list(value)
            if not values:
                return []
            if len(values) not in lengths:
                expected = " or ".join(str(length) for length in sorted(lengths))
                raise ValueError(
                    f"`use_rope_layers` must have {expected} entries, got {len(values)}"
                )
            normalized = []
            for index, item in enumerate(values):
                if item in (0, 1) or isinstance(item, bool):
                    normalized.append(bool(item))
                else:
                    raise ValueError(
                        f"`use_rope_layers[{index}]` must be a boolean or 0/1, got {item!r}"
                    )
            return normalized
        if value in (0, 1) or isinstance(value, bool):
            return bool(value)
        raise ValueError(f"`use_rope_layers` must be a boolean, 0/1, or per-layer schedule, got {value!r}")

    def _configure_rope(
        self,
        *,
        layer_types,
        num_hidden_layers,
        num_nextn_predict_layers,
        head_dim,
        attention_other_setting,
        rope_theta,
        partial_rotary_factor,
        partial_rotary_factors,
        rope_scaling,
        rope_parameters,
        yarn_only_types,
    ):
        total_layers = num_hidden_layers + num_nextn_predict_layers
        lengths = {num_hidden_layers, total_layers}

        if yarn_only_types is not None:
            if isinstance(yarn_only_types, str):
                yarn_only_types = [yarn_only_types]
            if not isinstance(yarn_only_types, Sequence) or isinstance(
                yarn_only_types, (bytes, bytearray)
            ):
                raise ValueError("`yarn_only_types` must be a sequence of layer types")
            yarn_only_types = list(yarn_only_types)
            invalid = [kind for kind in yarn_only_types if kind not in _KINDS]
            if invalid:
                raise ValueError(f"Unknown `yarn_only_types` entries: {invalid}")
        self.yarn_only_types = yarn_only_types

        if layer_types is None:
            kinds = ["full_attention"]
        else:
            kinds = []
            for kind in layer_types:
                if kind not in kinds:
                    kinds.append(kind)

        head_dim_by_kind = {
            "full_attention": head_dim,
            "sliding_attention": attention_other_setting["head_dim"],
        }

        # Resolve the per-layer schedules only when they were supplied. Per-kind
        # scaling may supply theta/factor values instead.
        theta_schedule = None
        if rope_theta is not _MISSING and rope_theta is not None:
            theta_schedule = self._resolve_rope_schedule(
                rope_theta,
                default=None,
                name="rope_theta",
                lengths=lengths,
                validator=lambda value, name: _finite_number(value, name, positive=True),
            )
        factor_schedule = None
        if (
            (partial_rotary_factor is not _MISSING and partial_rotary_factor is not None)
            or (partial_rotary_factors is not _MISSING and partial_rotary_factors is not None)
        ):
            factor_schedule = self._resolve_partial_rotary_schedule(
                partial_rotary_factor,
                partial_rotary_factors,
                lengths=lengths,
            )

        scaling_specs = {}
        if rope_scaling is not None:
            scaling_specs["rope_scaling"] = self._parse_rope_spec(rope_scaling, "rope_scaling")
        if rope_parameters is not None:
            scaling_specs["rope_parameters"] = self._parse_rope_spec(
                rope_parameters, "rope_parameters"
            )

        # Determine per-kind theta and partial factors from the schedules and
        # from any explicit per-kind values.
        resolved_theta = {}
        resolved_factor = {}
        resolved_type = {}
        resolved_scaling = {}

        layer_count_for_schedule = len(layer_types) if layer_types is not None else num_hidden_layers
        layer_kinds_for_schedule = (
            list(layer_types) if layer_types is not None else ["full_attention"] * num_hidden_layers
        )
        theta_values = (
            _normalize_schedule_lookup(theta_schedule, layer_count_for_schedule)
            if theta_schedule is not None
            else None
        )
        factor_values = (
            _normalize_schedule_lookup(factor_schedule, layer_count_for_schedule)
            if factor_schedule is not None
            else None
        )

        for kind in kinds:
            if theta_values is not None:
                kind_theta = {
                    theta
                    for candidate, theta in zip(layer_kinds_for_schedule, theta_values, strict=False)
                    if candidate == kind
                }
                if len(kind_theta) > 1:
                    raise ValueError(
                        f"`rope_theta` must agree within layer type {kind!r}, got {sorted(kind_theta)}"
                    )
                resolved_theta[kind] = next(iter(kind_theta), None)
            else:
                resolved_theta[kind] = None
            if factor_values is not None:
                kind_factor = {
                    factor
                    for candidate, factor in zip(layer_kinds_for_schedule, factor_values, strict=False)
                    if candidate == kind
                }
                if len(kind_factor) > 1:
                    raise ValueError(
                        f"`partial_rotary_factors` must agree within layer type {kind!r}, got {sorted(kind_factor)}"
                    )
                resolved_factor[kind] = next(iter(kind_factor), None)
            else:
                resolved_factor[kind] = None
            resolved_type[kind] = "default"
            resolved_scaling[kind] = {}

        # Merge scaling dictionaries per kind and validate consistency with the
        # schedules.
        for source_name, (is_nested, parsed) in scaling_specs.items():
            for kind in kinds:
                raw = parsed.get(kind) if is_nested else parsed
                if raw is None:
                    continue
                if not isinstance(raw, dict):
                    raise ValueError(f"`{source_name}` for {kind!r} must be a mapping")
                raw = dict(raw)
                rope_type = raw.pop("rope_type", None)
                legacy_type = raw.pop("type", None)
                if rope_type is not None and legacy_type is not None and rope_type != legacy_type:
                    raise ValueError(
                        f"Conflicting `rope_type` and `type` in `{source_name}` for {kind!r}"
                    )
                rope_type = rope_type if rope_type is not None else legacy_type
                if rope_type is None:
                    rope_type = "default"
                if rope_type not in _ROPE_TYPES:
                    raise ValueError(f"Unknown RoPE type {rope_type!r} in `{source_name}`")

                # Flat llama3 scaling can be restricted to selected layer kinds.
                restricted_to_default = False
                if (
                    not is_nested
                    and rope_type == "llama3"
                    and yarn_only_types is not None
                    and kind not in yarn_only_types
                ):
                    rope_type = "default"
                    restricted_to_default = True

                previous_type = resolved_type[kind]
                if (
                    previous_type != "default"
                    and rope_type != "default"
                    and previous_type != rope_type
                ):
                    raise ValueError(
                        f"Conflicting RoPE types for {kind!r}: "
                        f"{previous_type!r} and {rope_type!r}"
                    )
                if rope_type != "default":
                    resolved_type[kind] = rope_type

                explicit_theta = raw.pop("rope_theta", None)
                explicit_factor = raw.pop("partial_rotary_factor", None)
                explicit_head_dim = raw.pop("head_dim", None)
                if explicit_theta is not None:
                    explicit_theta = _finite_number(
                        explicit_theta, f"{source_name}.rope_theta", positive=True
                    )
                    if resolved_theta[kind] is None:
                        resolved_theta[kind] = explicit_theta
                    elif explicit_theta != resolved_theta[kind]:
                        raise ValueError(
                            f"Conflicting RoPE theta for {kind!r}: schedule "
                            f"{resolved_theta[kind]!r} vs {explicit_theta!r}"
                        )
                if explicit_factor is not None:
                    explicit_factor = _finite_number(
                        explicit_factor, f"{source_name}.partial_rotary_factor"
                    )
                    if not 0 < explicit_factor <= 1:
                        raise ValueError(
                            f"`partial_rotary_factor` must be in (0, 1], got {explicit_factor!r}"
                        )
                    if resolved_factor[kind] is None:
                        resolved_factor[kind] = explicit_factor
                    elif explicit_factor != resolved_factor[kind]:
                        raise ValueError(
                            f"Conflicting partial rotary factor for {kind!r}: schedule "
                            f"{resolved_factor[kind]!r} vs {explicit_factor!r}"
                        )
                if explicit_head_dim is not None:
                    explicit_head_dim = _positive_int(
                        explicit_head_dim, f"{source_name}.head_dim"
                    )
                    if explicit_head_dim != head_dim_by_kind[kind]:
                        raise ValueError(
                            f"Conflicting head_dim for {kind!r}: "
                            f"{head_dim_by_kind[kind]} vs {explicit_head_dim}"
                        )

                if rope_type == "default":
                    # Default RoPE has no scaling fields beyond theta/factor.
                    if raw and not restricted_to_default:
                        raise ValueError(
                            f"Unsupported fields for default RoPE in {source_name}: {sorted(raw)}"
                        )
                    continue

                allowed, required = self._rope_type_contract(rope_type)
                unknown = set(raw) - allowed
                if unknown:
                    raise ValueError(
                        f"Unknown fields for RoPE type {rope_type!r} in {source_name}: "
                        f"{sorted(unknown)}"
                    )
                missing = required - set(raw)
                if missing:
                    raise ValueError(
                        f"Incomplete {rope_type!r} RoPE parameters in {source_name}: "
                        f"missing {sorted(missing)}"
                    )
                validated = self._validate_rope_fields(
                    raw, rope_type, source_name, resolved_factor[kind] or 1.0, head_dim_by_kind[kind]
                )
                existing = resolved_scaling[kind]
                for key, value in validated.items():
                    if key in existing and existing[key] != value:
                        raise ValueError(
                            f"Conflicting RoPE parameter {key!r} for {kind!r}: "
                            f"{existing[key]!r} vs {value!r}"
                        )
                    existing[key] = value
        # Fill defaults for any kind without an explicit theta/factor.
        for kind in kinds:
            if resolved_theta[kind] is None:
                resolved_theta[kind] = 10000.0
            if resolved_factor[kind] is None:
                resolved_factor[kind] = 1.0

        # Validate rotary widths are positive even integers.
        for kind in kinds:
            factor = resolved_factor[kind]
            width = int(head_dim_by_kind[kind] * factor)
            if width <= 0 or width % 2 != 0:
                raise ValueError(
                    f"Rotary width for {kind!r} must be a positive even integer, got {width} "
                    f"(head_dim={head_dim_by_kind[kind]}, factor={factor})"
                )

        rope_parameters_out = {}
        for kind in kinds:
            params = {
                "rope_type": resolved_type[kind],
                "rope_theta": resolved_theta[kind],
                "partial_rotary_factor": resolved_factor[kind],
                "head_dim": head_dim_by_kind[kind],
            }
            params.update(resolved_scaling[kind])
            rope_parameters_out[kind] = params

        self.rope_parameters = rope_parameters_out
        # Keep schedule attributes consistent with the per-kind mapping.
        if layer_types is None:
            layer_kinds = ["full_attention"] * num_hidden_layers
        else:
            layer_kinds = list(layer_types)
        theta_list = [rope_parameters_out[kind]["rope_theta"] for kind in layer_kinds]
        factor_list = [
            rope_parameters_out[kind]["partial_rotary_factor"] for kind in layer_kinds
        ]
        self.rope_theta = theta_list[0] if len(set(theta_list)) == 1 else theta_list
        canonical_factor = factor_list[0] if len(set(factor_list)) == 1 else factor_list
        self.partial_rotary_factors = canonical_factor
        self.partial_rotary_factor = canonical_factor

    @staticmethod
    def _resolve_rope_schedule(value, *, default, name, lengths, validator):
        if value is _MISSING or value is None:
            return default
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            values = list(value)
            if len(values) not in lengths:
                expected = " or ".join(str(length) for length in sorted(lengths))
                raise ValueError(
                    f"`{name}` must have {expected} entries, got {len(values)}"
                )
            return [validator(item, f"{name}[{index}]") for index, item in enumerate(values)]
        return validator(value, name)

    def _resolve_partial_rotary_schedule(self, singular, plural, *, lengths):
        values = []
        for candidate in (singular, plural):
            if candidate is not _MISSING and candidate is not None:
                values.append(candidate)
        if not values:
            return 1.0

        def normalize(value, label):
            def check(item, name):
                item = _finite_number(item, name)
                if not 0 < item <= 1:
                    raise ValueError(f"`{label}` values must be in (0, 1], got {item!r}")
                return item

            if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
                items = list(value)
                if len(items) not in lengths:
                    expected = " or ".join(str(length) for length in sorted(lengths))
                    raise ValueError(
                        f"`{label}` must have {expected} entries, got {len(items)}"
                    )
                return [check(item, f"{label}[{index}]") for index, item in enumerate(items)]
            return check(value, label)

        normalized = [normalize(candidate, "partial_rotary_factor(s)") for candidate in values]
        if len(normalized) == 2:
            left, right = normalized
            if isinstance(left, list) or isinstance(right, list):
                left_list = left if isinstance(left, list) else [left] * len(right)
                right_list = right if isinstance(right, list) else [right] * len(left)
                if left_list != right_list:
                    raise ValueError(
                        "Conflicting aliases `partial_rotary_factor` and `partial_rotary_factors`"
                    )
                return left_list
            if left != right:
                raise ValueError(
                    "Conflicting aliases `partial_rotary_factor` and `partial_rotary_factors`"
                )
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
                unknown = sorted(key for key in spec if key not in _KINDS)
                raise ValueError(f"Unknown layer type(s) in `{label}`: {unknown}")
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
    def _rope_type_contract(rope_type: str):
        if rope_type == "linear":
            return {"factor"}, {"factor"}
        if rope_type == "dynamic":
            return {"factor"}, {"factor"}
        if rope_type == "yarn":
            return {
                "factor",
                "original_max_position_embeddings",
                "attention_factor",
                "beta_fast",
                "beta_slow",
                "mscale",
                "mscale_all_dim",
                "truncate",
            }, {"factor", "original_max_position_embeddings"}
        if rope_type == "longrope":
            return {
                "factor",
                "original_max_position_embeddings",
                "attention_factor",
                "short_factor",
                "long_factor",
                "short_mscale",
                "long_mscale",
                "truncate",
            }, {"original_max_position_embeddings", "short_factor", "long_factor"}
        if rope_type == "proportional":
            return {"factor"}, set()
        if rope_type == "llama3":
            return {
                "factor",
                "low_freq_factor",
                "high_freq_factor",
                "original_max_position_embeddings",
            }, {
                "factor",
                "low_freq_factor",
                "high_freq_factor",
                "original_max_position_embeddings",
            }
        return set(), set()

    @staticmethod
    def _validate_rope_fields(fields, rope_type, source_name, partial_factor, head_dim):
        out = {}
        for key, value in fields.items():
            if key == "factor":
                out[key] = _finite_number(value, f"{source_name}.factor", positive=True)
            elif key == "original_max_position_embeddings":
                out[key] = _positive_int(value, f"{source_name}.{key}")
            elif key in ("low_freq_factor", "high_freq_factor", "beta_fast", "beta_slow"):
                out[key] = _finite_number(value, f"{source_name}.{key}", positive=True)
            elif key in ("attention_factor", "mscale", "mscale_all_dim", "short_mscale", "long_mscale"):
                out[key] = _finite_number(value, f"{source_name}.{key}", nonnegative=True)
            elif key == "truncate":
                if not isinstance(value, bool):
                    raise ValueError(f"`{source_name}.truncate` must be a bool")
                out[key] = value
            elif key in ("short_factor", "long_factor"):
                if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
                    raise ValueError(f"`{source_name}.{key}` must be a sequence of numbers")
                values = [
                    _finite_number(item, f"{source_name}.{key}[{index}]", positive=True)
                    for index, item in enumerate(value)
                ]
                expected = int(head_dim * partial_factor) // 2
                if len(values) != expected:
                    raise ValueError(
                        f"`{source_name}.{key}` must have {expected} entries for rotary width "
                        f"{int(head_dim * partial_factor)}, got {len(values)}"
                    )
                out[key] = values
            else:
                raise ValueError(f"Unknown RoPE field {key!r}")
        if rope_type == "proportional" and "factor" not in out:
            out["factor"] = 1.0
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
    def sliding_attention_heads(self):
        return self.attention_other_setting["num_attention_heads"]

    @property
    def sliding_attention_key_value_heads(self):
        return self.attention_other_setting["num_attention_groups"]

    @property
    def sliding_attention_head_dim(self):
        return self.attention_other_setting["head_dim"]

    @property
    def sliding_attention(self):
        return SlidingAttentionConfig(
            attention_heads=self.sliding_attention_heads,
            key_value_heads=self.sliding_attention_key_value_heads,
            head_dim=self.sliding_attention_head_dim,
        )

    @property
    def moe_layers(self):
        if not self.use_moe:
            return []
        if self.moe_layers_enum is None:
            return list(range(3, self.num_hidden_layers))
        return list(self.moe_layers_enum)

    def validate_layer_type(self):
        layer_types = getattr(self, "layer_types", None)
        if layer_types is None:
            return
        allowed = {"full_attention", "sliding_attention"}
        if any(kind not in allowed for kind in layer_types):
            raise ValueError(
                f"`layer_types` entries must be in {sorted(allowed)}, got {layer_types}"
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


__all__ = ["Step3p5Config"]
