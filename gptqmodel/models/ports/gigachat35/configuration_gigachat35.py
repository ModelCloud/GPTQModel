# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GigaChat 3.5 configuration on the GPT-QModel 5.26 ABI."""

from __future__ import annotations

import math

from huggingface_hub.dataclasses import strict

from ..configuration import ModelingConfig
from ..rope_parameters import ROPE_INIT_FUNCTIONS, RopeParameters


_NORM_TYPES = (
    "LlamaRMSNorm",
    "ZeroCenteredRMSNorm",
    "GatedNorm",
    "ZeroCenteredGatedNorm",
)
_GATING_TYPES = (
    "gated_rmsnorm",
    "gated_rmsnorm_sigmoid",
    "gated_rmsnorm_sigmoid_zero_centered",
    "sigmoid_gate",
)
_ROPE_TYPES = frozenset(ROPE_INIT_FUNCTIONS) | {"default"}
_DEFAULT_FULL_ATTENTION_LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39)
_DEFAULT_YARN = {
    "rope_type": "yarn",
    "factor": 8.0,
    "original_max_position_embeddings": 32768,
    "beta_fast": 32,
    "beta_slow": 1,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
}


def _validate_index_list(name: str, values: list[int] | None, depth: int) -> list[int]:
    if values is None:
        return []
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} must be a list of layer indices")
    result = list(values)
    seen = set()
    for index in result:
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError(f"{name} must contain integers, got {index!r}")
        if index < 0 or index >= depth:
            raise ValueError(f"{name} contains out-of-range layer index {index}")
        if index in seen:
            raise ValueError(f"{name} contains duplicate layer index {index}")
        seen.add(index)
    return result


@strict
class GigaChat35Config(ModelingConfig):
    """Released GigaChat 3.5 configuration with explicit runtime fields."""

    model_type = "gigachat3_5"
    keys_to_ignore_at_inference = ["cache"]

    vocab_size: int = 128256
    hidden_size: int = 7168
    intermediate_size: int = 18432
    moe_intermediate_size: int = 2048
    num_hidden_layers: int = 40
    num_nextn_predict_layers: int = 0
    nextn_is_sparse: bool = False
    num_attention_heads: int = 64
    num_key_value_heads: int | None = 64
    n_shared_experts: int = 1
    n_routed_experts: int = 256
    routed_scaling_factor: float = 2.5
    kv_lora_rank: int | None = 512
    q_lora_rank: int | None = 1536
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    qk_nope_head_dim: int = 128
    qk_head_dim: int | None = None
    head_dim: int | None = None
    n_group: int = 1
    topk_group: int = 1
    num_experts_per_tok: int = 8
    first_k_dense_replace: int = 3
    norm_topk_prob: bool = True
    hidden_act: str = "silu"
    max_position_embeddings: int = 262144
    initializer_range: float = 0.006
    rms_norm_eps: float = 1e-6
    use_cache: bool = True
    pad_token_id: int | None = 2
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 2
    tie_word_embeddings: bool = False
    rope_theta: float | int = 100000.0
    rope_parameters: RopeParameters | dict | None = None
    rope_interleave: bool = True
    partial_rotary_factor: float = 1.0
    attention_bias: bool = False
    attention_dropout: float = 0.0
    norm_type: str = "ZeroCenteredGatedNorm"
    layernorm_type: str = "pre_post"
    layernorm_gating_weight: float = 2.0
    gated_attention: bool = True
    use_shared_expert_sigmoid: bool = False
    use_mla_scaling_factor: bool = True
    linear_attention_type: str | None = "GigaChat35GatedDeltaNet"
    full_attention_layers: list[int] | None = None
    layer_types: list[str] | None = None
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    linear_num_key_heads: int = 32
    linear_num_value_heads: int = 64
    linear_gating_type: str = "gated_rmsnorm_sigmoid_zero_centered"
    linear_sigmoid_gate_scale: float = 2.0
    linear_attn_o_norm_eps: float | None = 1e-6
    swiglu_limit: float | int = 10.0

    def __post_init__(self, **kwargs):
        if self.architectures is None:
            self.architectures = ["GigaChat35ForCausalLM"]

        legacy_rope_scaling = kwargs.pop("rope_scaling", None)
        raw_rope_parameters = self.rope_parameters
        if raw_rope_parameters is None:
            rope_parameters = (
                dict(legacy_rope_scaling)
                if legacy_rope_scaling is not None
                else dict(_DEFAULT_YARN)
            )
        else:
            rope_parameters = dict(raw_rope_parameters)
        legacy_type = rope_parameters.pop("type", None)
        if legacy_type is not None:
            rope_parameters.setdefault("rope_type", legacy_type)
        rope_type = rope_parameters.get("rope_type")
        if rope_type is None:
            rope_parameters["rope_type"] = "yarn"
            rope_type = "yarn"
        if rope_type not in _ROPE_TYPES:
            raise ValueError(f"Unknown rope_type {rope_type!r}")
        if rope_type == "yarn":
            for key, value in _DEFAULT_YARN.items():
                if key == "rope_type":
                    continue
                rope_parameters.setdefault(key, value)
        self.rope_parameters = rope_parameters

        def positive(name: str, value):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

        def nonnegative(name: str, value):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {value!r}")

        positive("num_hidden_layers", self.num_hidden_layers)
        positive("hidden_size", self.hidden_size)
        positive("vocab_size", self.vocab_size)
        positive("num_attention_heads", self.num_attention_heads)
        nonnegative("num_nextn_predict_layers", self.num_nextn_predict_layers)
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        positive("num_key_value_heads", self.num_key_value_heads)

        if isinstance(self.first_k_dense_replace, bool) or not isinstance(
            self.first_k_dense_replace, int
        ):
            raise ValueError("first_k_dense_replace must be an integer")
        if not 0 <= self.first_k_dense_replace <= self.num_hidden_layers:
            raise ValueError(
                "first_k_dense_replace must be between 0 and num_hidden_layers"
            )
        if self.layernorm_type not in {"pre", "post", "pre_post"}:
            raise ValueError(
                "layernorm_type must be one of {'pre', 'post', 'pre_post'}"
            )
        if self.norm_type not in _NORM_TYPES:
            raise ValueError(f"norm_type must be one of {_NORM_TYPES}")
        if self.linear_gating_type not in _GATING_TYPES:
            raise ValueError(
                f"linear_gating_type must be one of {_GATING_TYPES}"
            )
        if self.hidden_act != "silu":
            raise ValueError(f"hidden_act must be 'silu', got {self.hidden_act!r}")
        if self.linear_attention_type not in (None, "GigaChat35GatedDeltaNet"):
            raise ValueError(
                f"Unsupported linear_attention_type {self.linear_attention_type!r}"
            )
        rotary_factor = rope_parameters.get("partial_rotary_factor", self.partial_rotary_factor)
        if (
            isinstance(rotary_factor, bool)
            or not isinstance(rotary_factor, (int, float))
            or not 0.0 <= rotary_factor <= 1.0
        ):
            raise ValueError("partial_rotary_factor must be between 0 and 1")

        if self.linear_attention_type is None:
            self.full_attention_layers = list(range(self.num_hidden_layers))
            derived = ["full_attention"] * self.num_hidden_layers
        else:
            requested = (
                list(_DEFAULT_FULL_ATTENTION_LAYERS)
                if self.full_attention_layers is None
                else self.full_attention_layers
            )
            self.full_attention_layers = _validate_index_list(
                "full_attention_layers", requested, self.num_hidden_layers
            )
            full = set(self.full_attention_layers)
            derived = [
                "full_attention" if index in full else "linear_attention"
                for index in range(self.num_hidden_layers)
            ]
        if self.layer_types is not None and list(self.layer_types) != derived:
            raise ValueError("layer_types must match full_attention_layers")
        self.layer_types = derived

        has_full = "full_attention" in derived
        has_linear = "linear_attention" in derived

        if self.qk_head_dim is None:
            self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        elif self.qk_head_dim != self.qk_nope_head_dim + self.qk_rope_head_dim:
            raise ValueError(
                "qk_head_dim must equal qk_nope_head_dim + qk_rope_head_dim"
            )
        if self.head_dim is not None and self.head_dim != self.qk_rope_head_dim:
            raise ValueError("head_dim must equal qk_rope_head_dim")
        self.head_dim = self.qk_rope_head_dim

        if has_full:
            if self.num_key_value_heads != self.num_attention_heads:
                raise ValueError(
                    "num_key_value_heads must equal num_attention_heads for MLA"
                )
            positive("qk_rope_head_dim", self.qk_rope_head_dim)
            nonnegative("qk_nope_head_dim", self.qk_nope_head_dim)
            positive("v_head_dim", self.v_head_dim)
            if (
                self.kv_lora_rank is None
                or isinstance(self.kv_lora_rank, bool)
                or not isinstance(self.kv_lora_rank, int)
                or self.kv_lora_rank < 1
            ):
                raise ValueError("kv_lora_rank must be positive")
            if self.q_lora_rank is not None and (
                isinstance(self.q_lora_rank, bool)
                or not isinstance(self.q_lora_rank, int)
                or self.q_lora_rank < 1
            ):
                raise ValueError("q_lora_rank must be positive when supplied")
            pairs = self.qk_rope_head_dim * rotary_factor / 2
            # An exported factor is width / head_dim. Ignore a one-ULP
            # overshoot when reloading that exact pair boundary.
            rotary_width = 2 * math.ceil(math.nextafter(pairs, -math.inf))
            if rotary_width > self.qk_rope_head_dim:
                raise ValueError(
                    "rounded rotary width exceeds qk_rope_head_dim "
                    f"({rotary_width} > {self.qk_rope_head_dim})"
                )
            effective_factor = rotary_width / self.qk_rope_head_dim
            # Shared RoPE initializers truncate the product to an integer.
            if int(self.qk_rope_head_dim * effective_factor) < rotary_width:
                effective_factor = math.nextafter(effective_factor, math.inf)
            rope_parameters["partial_rotary_factor"] = effective_factor

        if has_linear:
            positive("linear_num_key_heads", self.linear_num_key_heads)
            positive("linear_num_value_heads", self.linear_num_value_heads)
            if self.linear_num_value_heads % self.linear_num_key_heads:
                raise ValueError(
                    "linear_num_value_heads must be divisible by linear_num_key_heads"
                )
            positive("linear_key_head_dim", self.linear_key_head_dim)
            positive("linear_value_head_dim", self.linear_value_head_dim)
            positive("linear_conv_kernel_dim", self.linear_conv_kernel_dim)

        if self.first_k_dense_replace > 0:
            positive("intermediate_size", self.intermediate_size)
        if self.num_hidden_layers > self.first_k_dense_replace:
            positive("n_routed_experts", self.n_routed_experts)
            positive("n_shared_experts", self.n_shared_experts)
            positive("moe_intermediate_size", self.moe_intermediate_size)
            positive("n_group", self.n_group)
            if self.n_routed_experts % self.n_group:
                raise ValueError("n_group must divide n_routed_experts")
            per_group = self.n_routed_experts // self.n_group
            if per_group < 2:
                raise ValueError(
                    "n_group must leave at least two experts in every group"
                )
            if not 1 <= self.topk_group <= self.n_group:
                raise ValueError("topk_group must be between 1 and n_group")
            if not 1 <= self.num_experts_per_tok <= self.topk_group * per_group:
                raise ValueError(
                    "num_experts_per_tok exceeds the retained experts"
                )

        if self.linear_attn_o_norm_eps is None:
            self.linear_attn_o_norm_eps = self.rms_norm_eps

        super().__post_init__(**kwargs)


__all__ = ["GigaChat35Config"]
