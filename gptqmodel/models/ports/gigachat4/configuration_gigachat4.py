# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GigaChat 4 configuration on the GPT-QModel 5.26 ABI."""

from __future__ import annotations

from huggingface_hub.dataclasses import strict

from ..configuration import ModelingConfig
from ..rope_parameters import ROPE_INIT_FUNCTIONS, RopeParameters


_NORM_TYPES = ("LlamaRMSNorm", "ZeroCenteredRMSNorm", "GatedNorm", "ZeroCenteredGatedNorm")
_GATING_TYPES = (
    "gated_rmsnorm",
    "gated_rmsnorm_sigmoid",
    "gated_rmsnorm_sigmoid_zero_centered",
    "sigmoid_gate",
)
_ROPE_TYPES = frozenset(ROPE_INIT_FUNCTIONS) | {"default"}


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
class GigaChat4Config(ModelingConfig):
    """Released GigaChat 4 configuration with explicit runtime fields."""

    model_type = "gigachat4"
    keys_to_ignore_at_inference = ["cache"]

    vocab_size: int = 128256
    hidden_size: int = 7168
    intermediate_size: int = 18432
    moe_intermediate_size: int = 2048
    num_hidden_layers: int = 64
    num_nextn_predict_layers: int = 0
    nextn_is_sparse: bool = False
    nextn_is_linear: bool = False
    num_attention_heads: int = 64
    num_key_value_heads: int | None = 64
    n_shared_experts: int = 1
    n_routed_experts: int = 256
    routed_scaling_factor: float = 2.5
    kv_lora_rank: int | None = 512
    q_lora_rank: int | None = 1536
    num_krope_heads: int = 1
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    qk_head_dim: int | None = None
    head_dim: int | None = None
    n_group: int = 1
    topk_group: int = 1
    num_experts_per_tok: int = 8
    first_k_dense_replace: int = 3
    norm_topk_prob: bool = True
    hidden_act: str = "silu"
    max_position_embeddings: int = 1048576
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    use_cache: bool = False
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
    norm_type: str = "GatedNorm"
    indexer_norm_type: str = "LlamaRMSNorm"
    indexer_norm_eps: float = 1e-6
    layernorm_type: str = "pre_post"
    layernorm_gating_weight: float = 2.0
    gated_attention: bool = True
    use_shared_expert_sigmoid: bool = False
    use_mla_scaling_factor: bool = True
    linear_attention_type: str | None = "GigaChat4GatedDeltaNet"
    full_attention_layers: list[int] | None = None
    dense_attention_layers: list[int] | None = None
    index_n_heads: int | None = None
    index_head_dim: int | None = None
    index_topk: int | None = None
    indexer_rotate_activation_enabled: bool | None = None
    layer_types: list[str] | None = None
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    linear_num_key_heads: int = 32
    linear_num_value_heads: int = 64
    linear_gating_type: str = "gated_rmsnorm_sigmoid"
    linear_use_short_conv: bool = True
    linear_sigmoid_gate_scale: float = 2.0
    linear_attn_o_norm_eps: float | None = None
    swiglu_limit: float | int = 0.0
    final_logit_softcapping: float | int | None = None

    def __post_init__(self, **kwargs):
        if self.architectures is None:
            self.architectures = ["GigaChat4ForCausalLM"]
        legacy_rope_scaling = kwargs.pop("rope_scaling", None)
        rope_parameters = self.rope_parameters
        if rope_parameters is None:
            if legacy_rope_scaling is None:
                rope_parameters = {"rope_type": "default", "rope_theta": self.rope_theta}
            else:
                rope_parameters = dict(legacy_rope_scaling)
        else:
            rope_parameters = dict(rope_parameters)
        legacy_type = rope_parameters.pop("type", None)
        if legacy_type is not None:
            rope_parameters.setdefault("rope_type", legacy_type)
        if not rope_parameters.get("rope_type"):
            rope_parameters["rope_type"] = "default"
        if rope_parameters["rope_type"] not in _ROPE_TYPES:
            raise ValueError(f"Unknown rope_type {rope_parameters['rope_type']!r}")
        self.rope_parameters = rope_parameters

        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.qk_head_dim is None:
            self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        elif self.qk_head_dim != self.qk_nope_head_dim + self.qk_rope_head_dim:
            raise ValueError("qk_head_dim must equal qk_nope_head_dim + qk_rope_head_dim")
        if self.head_dim is not None and self.head_dim != self.qk_rope_head_dim:
            raise ValueError("head_dim must equal qk_rope_head_dim")
        self.head_dim = self.qk_rope_head_dim

        if self.linear_attn_o_norm_eps is None:
            self.linear_attn_o_norm_eps = self.rms_norm_eps

        if self.layernorm_type not in {"pre", "post", "pre_post"}:
            raise ValueError(f"layernorm_type must be one of {{'pre', 'post', 'pre_post'}}, got {self.layernorm_type!r}")
        if self.norm_type not in _NORM_TYPES:
            raise ValueError(f"norm_type must be one of {_NORM_TYPES}, got {self.norm_type!r}")
        if self.indexer_norm_type not in _NORM_TYPES:
            raise ValueError(
                f"indexer_norm_type must be one of {_NORM_TYPES}, got {self.indexer_norm_type!r}"
            )
        if self.linear_gating_type not in _GATING_TYPES:
            raise ValueError(
                f"linear_gating_type must be one of {_GATING_TYPES}, got {self.linear_gating_type!r}"
            )
        if self.hidden_act != "silu":
            raise ValueError(f"hidden_act must be 'silu', got {self.hidden_act!r}")
        if not self.linear_use_short_conv:
            raise ValueError("linear_use_short_conv must be True")
        if self.linear_attention_type not in (None, "GigaChat4GatedDeltaNet"):
            raise ValueError(f"Unsupported linear_attention_type {self.linear_attention_type!r}")
        if self.nextn_is_sparse or self.nextn_is_linear:
            raise ValueError("Sparse and linear draft variants are not supported")

        def positive(name: str, value):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")

        positive("num_hidden_layers", self.num_hidden_layers)
        positive("hidden_size", self.hidden_size)
        positive("vocab_size", self.vocab_size)
        if isinstance(self.num_nextn_predict_layers, bool) or not isinstance(self.num_nextn_predict_layers, int) or self.num_nextn_predict_layers < 0:
            raise ValueError("num_nextn_predict_layers must be a non-negative integer")
        if isinstance(self.first_k_dense_replace, bool) or not isinstance(self.first_k_dense_replace, int):
            raise ValueError("first_k_dense_replace must be an integer")
        if not 0 <= self.first_k_dense_replace <= self.num_hidden_layers:
            raise ValueError("first_k_dense_replace must be between 0 and num_hidden_layers")
        if self.rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be positive")
        if self.indexer_norm_eps <= 0:
            raise ValueError("indexer_norm_eps must be positive")
        if self.linear_attn_o_norm_eps <= 0:
            raise ValueError("linear_attn_o_norm_eps must be positive")

        if self.linear_attention_type is None:
            self.full_attention_layers = list(range(self.num_hidden_layers))
            derived = ["full_attention"] * self.num_hidden_layers
        else:
            self.full_attention_layers = _validate_index_list(
                "full_attention_layers", self.full_attention_layers, self.num_hidden_layers
            )
            full = set(self.full_attention_layers)
            derived = [
                "full_attention" if index in full else "linear_attention"
                for index in range(self.num_hidden_layers)
            ]
        self.dense_attention_layers = _validate_index_list(
            "dense_attention_layers", self.dense_attention_layers, self.num_hidden_layers
        )
        full_set = set(self.full_attention_layers)
        if any(index not in full_set for index in self.dense_attention_layers):
            raise ValueError("dense_attention_layers must be a subset of full_attention_layers")
        if self.layer_types is not None and list(self.layer_types) != derived:
            raise ValueError("layer_types must match full_attention_layers")
        self.layer_types = derived

        dense_set = set(self.dense_attention_layers)
        full_indices = [index for index in self.full_attention_layers if index not in dense_set]
        has_full = bool(self.full_attention_layers)
        has_linear = "linear_attention" in derived
        has_dsa = bool(full_indices)
        rotary_width = 0

        if has_full:
            positive("num_attention_heads", self.num_attention_heads)
            positive("num_key_value_heads", self.num_key_value_heads)
            if self.num_key_value_heads != self.num_attention_heads:
                raise ValueError("MLA requires num_key_value_heads == num_attention_heads")
            positive("v_head_dim", self.v_head_dim)
            positive("qk_rope_head_dim", self.qk_rope_head_dim)
            if isinstance(self.qk_nope_head_dim, bool) or not isinstance(self.qk_nope_head_dim, int):
                raise ValueError(
                    f"qk_nope_head_dim must be an integer, got {self.qk_nope_head_dim!r}"
                )
            if self.qk_nope_head_dim < 0:
                raise ValueError("qk_nope_head_dim must be non-negative")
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
            if self.num_krope_heads != 1:
                raise ValueError("num_krope_heads must be 1")
            if not 0 <= self.partial_rotary_factor <= 1:
                raise ValueError("partial_rotary_factor must be between 0 and 1")
            rotary_width = int(self.qk_rope_head_dim * self.partial_rotary_factor)
            if rotary_width % 2:
                raise ValueError("Rotary widths must be compatible even pairs")
            if rotary_width > self.qk_rope_head_dim:
                raise ValueError("Rotary width must fit within qk_rope_head_dim")

        if has_linear:
            positive("linear_num_key_heads", self.linear_num_key_heads)
            positive("linear_num_value_heads", self.linear_num_value_heads)
            if self.linear_num_value_heads % self.linear_num_key_heads:
                raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads")
            positive("linear_key_head_dim", self.linear_key_head_dim)
            positive("linear_value_head_dim", self.linear_value_head_dim)
            positive("linear_conv_kernel_dim", self.linear_conv_kernel_dim)

        if has_dsa or self.dense_attention_layers:
            positive("index_n_heads", self.index_n_heads)
            positive("index_head_dim", self.index_head_dim)
            positive("index_topk", self.index_topk)
            if self.index_head_dim < rotary_width:
                raise ValueError("index_head_dim must cover the rotary width")

        if self.swiglu_limit < 0:
            raise ValueError("swiglu_limit must be non-negative")
        if self.final_logit_softcapping is not None and self.final_logit_softcapping <= 0:
            raise ValueError("final_logit_softcapping must be positive when supplied")

        has_moe = self.num_hidden_layers > self.first_k_dense_replace
        if has_moe:
            positive("n_routed_experts", self.n_routed_experts)
            positive("n_shared_experts", self.n_shared_experts)
            positive("moe_intermediate_size", self.moe_intermediate_size)
            if self.n_group < 1 or self.n_routed_experts % self.n_group:
                raise ValueError("n_group must divide n_routed_experts")
            if self.n_routed_experts // self.n_group < 2:
                raise ValueError("Each expert group must contain at least two experts")
            if not 1 <= self.topk_group <= self.n_group:
                raise ValueError("topk_group must be between 1 and n_group")
            if not 1 <= self.num_experts_per_tok <= self.topk_group * (
                self.n_routed_experts // self.n_group
            ):
                raise ValueError("num_experts_per_tok exceeds the selected expert groups")
        if self.first_k_dense_replace:
            positive("intermediate_size", self.intermediate_size)

        super().__post_init__(**kwargs)

    def is_dsa_attention_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.full_attention_layers and layer_idx not in self.dense_attention_layers

    @property
    def attention_type(self) -> str:
        if any(self.is_dsa_attention_layer(index) for index in range(self.num_hidden_layers)):
            return "LlamaLatentSparseAttention"
        return "LlamaLatentAttention"

    @property
    def _use_pre_layernorm(self) -> bool:
        return self.layernorm_type in {"pre", "pre_post"}

    @property
    def _use_post_layernorm(self) -> bool:
        return self.layernorm_type in {"post", "pre_post"}


__all__ = ["GigaChat4Config"]
