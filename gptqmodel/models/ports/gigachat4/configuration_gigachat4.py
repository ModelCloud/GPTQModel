# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GigaChat 4 configuration on the GPT-QModel 5.26 ABI."""

from huggingface_hub.dataclasses import strict

from ..configuration import ModelingConfig
from ..rope_parameters import RopeParameters


_NORM_TYPES = ("LlamaRMSNorm", "ZeroCenteredRMSNorm", "GatedNorm", "ZeroCenteredGatedNorm")
_GATING_TYPES = (
    "gated_rmsnorm",
    "gated_rmsnorm_sigmoid",
    "gated_rmsnorm_sigmoid_zero_centered",
    "sigmoid_gate",
)
_ATTENTION_TYPES = ("LlamaLatentAttention", "LlamaLatentSparseAttention")
_LINEAR_ATTENTION_TYPES = (None, "GigaChat4GatedDeltaNet")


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
    num_key_value_heads: int = 64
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
    max_position_embeddings: int = 1048576
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    use_cache: bool = False
    pad_token_id: int = 2
    bos_token_id: int = 1
    eos_token_id: int | list[int] | None = 2
    tie_word_embeddings: bool = False
    rope_theta: float | int = 100000.0
    rope_parameters: RopeParameters | dict | None = None
    rope_interleave: bool = True
    partial_rotary_factor: float = 1.0
    attention_bias: bool = False
    attention_dropout: float = 0.0
    attention_type: str | None = None
    num_krope_heads: int = 1
    norm_type: str = "GatedNorm"
    indexer_norm_type: str = "LlamaRMSNorm"
    indexer_norm_eps: float | None = None
    layernorm_type: str = "pre_post"
    layernorm_gating_weight: float = 2.0
    gated_attention: bool = True
    use_shared_expert_sigmoid: bool = False
    use_mla_scaling_factor: bool = True
    linear_attention_type: str | None = "GigaChat4GatedDeltaNet"
    full_attention_layers: list[int] | None = None
    dense_attention_layers: list[int] | None = None
    layer_types: list[str] | None = None
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_conv_kernel_dim: int = 4
    linear_num_key_heads: int = 32
    linear_num_value_heads: int = 64
    linear_use_short_conv: bool = True
    linear_gating_type: str = "gated_rmsnorm_sigmoid"
    linear_sigmoid_gate_scale: float = 2.0
    linear_attn_o_norm_eps: float | None = None
    swiglu_limit: float | int = 0.0
    final_logit_softcapping: float | int | None = None
    index_n_heads: int | None = None
    index_head_dim: int | None = None
    index_topk: int | None = None
    indexer_rotate_activation_enabled: bool | None = None

    def __post_init__(self, **kwargs):
        legacy_rope_scaling = kwargs.pop("rope_scaling", None)
        if self.rope_parameters is None:
            self.rope_parameters = (
                {"rope_type": "default"}
                if legacy_rope_scaling is None
                else legacy_rope_scaling
            )
        self.rope_parameters = dict(self.rope_parameters)
        legacy_type = self.rope_parameters.pop("type", None)
        if legacy_type is not None:
            self.rope_parameters.setdefault("rope_type", legacy_type)
        self.rope_parameters.setdefault("rope_type", "default")

        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        if self.qk_head_dim is None:
            self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        elif self.qk_head_dim != self.qk_nope_head_dim + self.qk_rope_head_dim:
            raise ValueError("qk_head_dim must equal qk_nope_head_dim + qk_rope_head_dim")
        self.head_dim = self.qk_rope_head_dim

        if self.linear_attn_o_norm_eps is None:
            self.linear_attn_o_norm_eps = self.rms_norm_eps
        if self.indexer_norm_eps is None:
            self.indexer_norm_eps = 1e-6

        if self.layernorm_type not in {"pre", "post", "pre_post"}:
            raise ValueError(
                f"layernorm_type must be one of {{'pre', 'post', 'pre_post'}}, got {self.layernorm_type!r}"
            )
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
        if self.linear_attention_type not in _LINEAR_ATTENTION_TYPES:
            raise ValueError(
                f"linear_attention_type must be one of {_LINEAR_ATTENTION_TYPES}, "
                f"got {self.linear_attention_type!r}"
            )
        if self.num_hidden_layers < 1:
            raise ValueError("num_hidden_layers must be positive")
        if self.num_attention_heads < 1 or self.num_key_value_heads < 1:
            raise ValueError("num_attention_heads and num_key_value_heads must be positive")
        if self.rms_norm_eps <= 0:
            raise ValueError("rms_norm_eps must be positive")
        if self.linear_attn_o_norm_eps <= 0:
            raise ValueError("linear_attn_o_norm_eps must be positive")
        if self.indexer_norm_eps <= 0:
            raise ValueError("indexer_norm_eps must be positive")
        if self.swiglu_limit < 0:
            raise ValueError("swiglu_limit must be non-negative")
        if self.final_logit_softcapping is not None and self.final_logit_softcapping <= 0:
            raise ValueError("final_logit_softcapping must be positive when supplied")
        if not 0 <= self.first_k_dense_replace <= self.num_hidden_layers:
            raise ValueError("first_k_dense_replace must be between 0 and num_hidden_layers")

        if self.num_nextn_predict_layers > 0 and (self.nextn_is_sparse or self.nextn_is_linear):
            raise ValueError(
                "GigaChat 4 MTP supports only dense MLA layers; nextn_is_sparse and nextn_is_linear must be false"
            )

        if self.attention_type is None:
            self.attention_type = (
                "LlamaLatentSparseAttention"
                if self.index_topk is not None
                else "LlamaLatentAttention"
            )
        if self.attention_type not in _ATTENTION_TYPES:
            raise ValueError(
                f"attention_type must be one of {_ATTENTION_TYPES}, got {self.attention_type!r}"
            )

        if self.linear_attention_type is None:
            self.full_attention_layers = list(range(self.num_hidden_layers))
            derived = ["full_attention"] * self.num_hidden_layers
        else:
            if self.full_attention_layers is None:
                self.full_attention_layers = []
            else:
                self.full_attention_layers = list(self.full_attention_layers)
            if any(
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
                or index >= self.num_hidden_layers
                for index in self.full_attention_layers
            ):
                raise ValueError("full_attention_layers indices must be within num_hidden_layers")
            full = set(self.full_attention_layers)
            derived = [
                "full_attention" if index in full else "linear_attention"
                for index in range(self.num_hidden_layers)
            ]
        if self.layer_types is not None and list(self.layer_types) != derived:
            raise ValueError("layer_types must match full_attention_layers")
        self.layer_types = derived

        if self.dense_attention_layers is None:
            self.dense_attention_layers = []
        else:
            self.dense_attention_layers = list(self.dense_attention_layers)
        if any(
            isinstance(index, bool) or not isinstance(index, int)
            for index in self.dense_attention_layers
        ):
            raise ValueError("dense_attention_layers must contain only integer layer indices")
        if len(set(self.dense_attention_layers)) != len(self.dense_attention_layers):
            raise ValueError("dense_attention_layers must contain unique layer indices")
        if self.dense_attention_layers and self.attention_type != "LlamaLatentSparseAttention":
            raise ValueError(
                "dense_attention_layers is supported only with attention_type='LlamaLatentSparseAttention'"
            )
        invalid_dense = set(self.dense_attention_layers) - set(range(self.num_hidden_layers))
        if invalid_dense:
            raise ValueError("dense_attention_layers contains out-of-range layer indices")
        non_full_dense = set(self.dense_attention_layers) - set(self.full_attention_layers)
        if non_full_dense:
            raise ValueError(
                "dense_attention_layers must be a subset of full_attention_layers"
            )

        has_linear = "linear_attention" in derived
        if has_linear:
            if self.linear_num_key_heads < 1 or self.linear_num_value_heads < 1:
                raise ValueError("linear head counts must be positive")
            if self.linear_num_value_heads % self.linear_num_key_heads:
                raise ValueError(
                    "linear_num_value_heads must be divisible by linear_num_key_heads"
                )
            if self.linear_key_head_dim < 1 or self.linear_value_head_dim < 1:
                raise ValueError("linear_key_head_dim and linear_value_head_dim must be positive")
            if self.linear_conv_kernel_dim < 1:
                raise ValueError("linear_conv_kernel_dim must be positive")

        if self.full_attention_layers:
            if self.qk_rope_head_dim < 1:
                raise ValueError("qk_rope_head_dim must be positive")
            if self.v_head_dim < 1:
                raise ValueError("v_head_dim must be positive")
            if self.qk_nope_head_dim < 0:
                raise ValueError("qk_nope_head_dim must be non-negative")
            if self.num_key_value_heads != self.num_attention_heads:
                raise ValueError(
                    "GigaChat 4 MLA requires num_key_value_heads to equal num_attention_heads"
                )
            if self.kv_lora_rank is None or self.kv_lora_rank < 1:
                raise ValueError("GigaChat 4 MLA requires a positive kv_lora_rank")
            if self.q_lora_rank is not None and self.q_lora_rank < 1:
                raise ValueError("q_lora_rank must be positive when supplied")

        if self.index_topk is not None:
            if self.index_topk < 1:
                raise ValueError("index_topk must be positive")
            if self.index_n_heads is None or self.index_n_heads < 1:
                raise ValueError("index_n_heads must be positive when index_topk is set")
            if self.index_head_dim is None or self.index_head_dim < 1:
                raise ValueError("index_head_dim must be positive when index_topk is set")
            if self.index_head_dim < self.qk_rope_head_dim:
                raise ValueError("index_head_dim must cover qk_rope_head_dim")
        else:
            if self.index_n_heads is not None and self.index_n_heads < 1:
                raise ValueError("index_n_heads must be positive when supplied")
            if self.index_head_dim is not None and self.index_head_dim < 1:
                raise ValueError("index_head_dim must be positive when supplied")

        if self.num_hidden_layers > self.first_k_dense_replace:
            if self.n_routed_experts < 2:
                raise ValueError("n_routed_experts must be at least two")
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

        super().__post_init__(**kwargs)
        if self.full_attention_layers:
            factor = self.rope_parameters.get("partial_rotary_factor", 1.0)
            if not 0 <= factor <= 1:
                raise ValueError(f"partial_rotary_factor must be between 0 and 1, got {factor!r}")
            width = int(self.qk_rope_head_dim * factor)
            if width + width % 2 > self.qk_rope_head_dim:
                raise ValueError("Rotary pairs must fit within qk_rope_head_dim")

    def is_dsa_attention_layer(self, layer_idx: int) -> bool:
        """Return whether a main-model layer owns and uses the DSA indexer."""

        return (
            self.index_topk is not None
            and layer_idx in self.full_attention_layers
            and layer_idx not in self.dense_attention_layers
        )

    @property
    def _use_pre_layernorm(self) -> bool:
        return self.layernorm_type in {"pre", "pre_post"}

    @property
    def _use_post_layernorm(self) -> bool:
        return self.layernorm_type in {"post", "pre_post"}
__all__ = ["GigaChat4Config"]
