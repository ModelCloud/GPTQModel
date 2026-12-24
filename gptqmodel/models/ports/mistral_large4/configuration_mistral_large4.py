# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# Transformers 5.26.0 reference: Copyright 2026 HuggingFace Inc. team. All rights reserved.
# GPT-QModel changes include canonical names and local runtime integration. See NOTICE.
"""Normalized configuration for Mistral-Large-4 and its Pixtral vision tower."""

from __future__ import annotations

import math

from ..configuration import ModelingConfig


def _positive_int(name: str, value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _nonnegative_int(name: str, value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _positive_float(name: str, value: object) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return float(value)


class MistralLarge4TextConfig(ModelingConfig):
    """Text decoder geometry, LeRoPE and per-layer sparse-attention schedules."""

    model_type = "mistral_large4_text"
    attribute_map = {"num_local_experts": "n_routed_experts"}

    vocab_size: int = 204800
    hidden_size: int = 6144
    intermediate_size: int = 24576
    moe_intermediate_size: int = 6144
    num_hidden_layers: int = 72
    num_attention_heads: int = 64
    num_key_value_heads: int = 64
    n_shared_experts: int = 1
    n_routed_experts: int = 128
    num_experts_per_tok: int = 4
    output_router_logits: bool = False
    routed_scaling_factor: float = 1.0
    kv_lora_rank: int = 512
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    qk_nope_head_dim: int = 64
    qk_head_dim: int | None = None
    n_group: int = 1
    topk_group: int = 1
    hidden_act: str = "silu"
    max_position_embeddings: int = 1048576
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-5
    use_cache: bool = True
    pad_token_id: int | None = None
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 2
    tie_word_embeddings: bool = False
    rope_parameters: dict | None = None
    mlp_layer_types: list[str] | None = None
    attention_bias: bool = False
    attention_dropout: float | int = 0.0
    index_topk: int = 2048
    index_head_dim: int = 128
    index_n_heads: int = 32
    head_dim: int | None = None
    first_k_dense_replace: int = 1
    layer_types: list[str] | None = None
    indexer_types: list[str] | None = None
    no_rope_layers: list[int] | None = None
    kv_source_layers: list[int] | None = None
    final_logit_softcapping: float = 30.0
    no_rope_layer_interval: int = 4

    def __post_init__(self, **kwargs):
        vocab_size = _positive_int("vocab_size", self.vocab_size)
        hidden_size = _positive_int("hidden_size", self.hidden_size)
        intermediate_size = _positive_int("intermediate_size", self.intermediate_size)
        moe_intermediate_size = _positive_int("moe_intermediate_size", self.moe_intermediate_size)
        layers_hidden = _positive_int("num_hidden_layers", self.num_hidden_layers)
        attention_heads = _positive_int("num_attention_heads", self.num_attention_heads)
        key_value_heads = _positive_int("num_key_value_heads", self.num_key_value_heads)
        routed_experts = _positive_int("n_routed_experts", self.n_routed_experts)
        shared_experts = _positive_int("n_shared_experts", self.n_shared_experts)
        experts_per_token = _positive_int("num_experts_per_tok", self.num_experts_per_tok)
        groups = _positive_int("n_group", self.n_group)
        topk_group = _positive_int("topk_group", self.topk_group)
        kv_lora_rank = _positive_int("kv_lora_rank", self.kv_lora_rank)
        qk_rope_head_dim = _positive_int("qk_rope_head_dim", self.qk_rope_head_dim)
        qk_nope_head_dim = _positive_int("qk_nope_head_dim", self.qk_nope_head_dim)
        v_head_dim = _positive_int("v_head_dim", self.v_head_dim)
        index_topk = _positive_int("index_topk", self.index_topk)
        index_head_dim = _positive_int("index_head_dim", self.index_head_dim)
        index_n_heads = _positive_int("index_n_heads", self.index_n_heads)
        first_dense = _nonnegative_int("first_k_dense_replace", self.first_k_dense_replace)
        rope_width = _positive_int("qk_rope_head_dim", self.qk_rope_head_dim)
        qk_head_dim = qk_nope_head_dim + qk_rope_head_dim

        if self.qk_head_dim is not None and self.qk_head_dim != qk_head_dim:
            raise ValueError(
                f"qk_head_dim must equal qk_nope_head_dim + qk_rope_head_dim ({qk_head_dim}), got {self.qk_head_dim}"
            )
        if self.head_dim is not None and self.head_dim != rope_width:
            raise ValueError(f"head_dim is the rotary width and must equal qk_rope_head_dim ({rope_width}), got {self.head_dim}")
        if attention_heads % key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if key_value_heads != attention_heads:
            raise ValueError("Mistral-Large-4 MLA requires num_key_value_heads == num_attention_heads")
        if qk_rope_head_dim % 2:
            raise ValueError("qk_rope_head_dim must be even")
        if qk_rope_head_dim > 128 or index_head_dim < qk_rope_head_dim:
            raise ValueError("qk_rope_head_dim must fit in both the attention and indexer head widths")
        if routed_experts % groups:
            raise ValueError("n_routed_experts must be divisible by n_group")
        if routed_experts // groups < 2:
            raise ValueError("each expert group needs at least two experts")
        if topk_group < 1 or topk_group > groups:
            raise ValueError("topk_group must be between 1 and n_group")
        if experts_per_token > topk_group * (routed_experts // groups):
            raise ValueError("num_experts_per_tok exceeds the selected expert-group capacity")
        if self.n_group != 1 or self.topk_group != 1:
            raise ValueError("Mistral-Large-4 routing uses one full expert group")

        if self.rope_parameters is None:
            self.rope_parameters = {
                "rope_type": "yarn",
                "rope_theta": 10000.0,
                "factor": 2048.0,
                "original_max_position_embeddings": 512,
                "beta_fast": 32.0,
                "beta_slow": 1.0,
                "attention_factor": 1.0,
            }
        if not isinstance(self.rope_parameters, dict):
            raise ValueError("rope_parameters must be a mapping")
        if self.rope_parameters.get("rope_type", "default") != "yarn":
            raise ValueError("Mistral-Large-4 LeRoPE requires rope_type='yarn'")

        if self.no_rope_layers is None:
            interval = _positive_int("no_rope_layer_interval", self.no_rope_layer_interval)
            self.no_rope_layers = [
                int((layer + 1) % interval != 0) for layer in range(layers_hidden)
            ]
        else:
            self.no_rope_layers = list(self.no_rope_layers)
        if len(self.no_rope_layers) != layers_hidden:
            raise ValueError(
                f"no_rope_layers must contain one entry per layer ({layers_hidden}), got {len(self.no_rope_layers)}"
            )
        if any(value not in (0, 1) for value in self.no_rope_layers):
            raise ValueError("no_rope_layers entries must be 0 or 1")

        if self.kv_source_layers is None:
            self.kv_source_layers = list(range(layers_hidden))
        else:
            self.kv_source_layers = [int(source) for source in self.kv_source_layers]
        if len(self.kv_source_layers) != layers_hidden:
            raise ValueError(
                f"kv_source_layers must contain one entry per layer ({layers_hidden}), got {len(self.kv_source_layers)}"
            )
        for layer_idx, source in enumerate(self.kv_source_layers):
            if source < 0 or source > layer_idx:
                raise ValueError(
                    f"Layer {layer_idx} must share KV with an earlier layer that owns its cache, got {source}."
                )
            if self.kv_source_layers[source] != source:
                raise ValueError(
                    f"Layer {layer_idx} must share KV with an earlier layer that owns its cache, got {source}."
                )

            if self.no_rope_layers[layer_idx] != self.no_rope_layers[source]:
                raise ValueError(f"Layer {layer_idx} and its KV producer {source} must use the same RoPE mode.")

        if self.indexer_types is None:
            pattern = kwargs.get("index_topk_pattern")
            if pattern is not None:
                if isinstance(pattern, str):
                    try:
                        self.indexer_types = [
                            {"F": "full", "S": "shared"}[character] for character in pattern
                        ]
                    except KeyError as exc:
                        raise ValueError(f"Unsupported indexer pattern character {exc.args[0]!r}") from None
                else:
                    self.indexer_types = list(pattern)
            else:
                frequency = max(int(kwargs.get("index_topk_freq", 1)), 1)
                offset = int(kwargs.get("index_skip_topk_offset", 2))
                self.indexer_types = [
                    "full" if (max(i - offset + 1, 0) % frequency) == 0 else "shared"
                    for i in range(layers_hidden)
                ]
        else:
            self.indexer_types = list(self.indexer_types)
        if len(self.indexer_types) != layers_hidden:
            raise ValueError(
                f"indexer_types must contain one entry per layer ({layers_hidden}), got {len(self.indexer_types)}"
            )
        seen_full = False
        for layer_idx, indexer_type in enumerate(self.indexer_types):
            if indexer_type not in ("full", "shared"):
                raise ValueError(f"Unsupported indexer type {indexer_type!r} at layer {layer_idx}")
            if indexer_type == "shared" and not seen_full:
                raise ValueError(f"Shared indexer layer {layer_idx} has no preceding full indexer producer")
            seen_full = seen_full or indexer_type == "full"

        if self.mlp_layer_types is None:
            n_dense = min(first_dense, layers_hidden)
            self.mlp_layer_types = ["dense"] * n_dense + ["sparse"] * (layers_hidden - n_dense)
        else:
            self.mlp_layer_types = list(self.mlp_layer_types)
        if len(self.mlp_layer_types) != layers_hidden:
            raise ValueError(
                f"mlp_layer_types must contain one entry per layer ({layers_hidden}), got {len(self.mlp_layer_types)}"
            )
        if any(layer_type not in ("dense", "sparse") for layer_type in self.mlp_layer_types):
            raise ValueError("mlp_layer_types entries must be 'dense' or 'sparse'")

        if self.layer_types is None:
            self.layer_types = ["indexed_attention"] * layers_hidden
        else:
            self.layer_types = [
                "indexed_attention" if layer_type == "deepseek_sparse_attention" else layer_type
                for layer_type in self.layer_types
            ]
        if len(self.layer_types) != layers_hidden:
            raise ValueError(
                f"layer_types must contain one entry per layer ({layers_hidden}), got {len(self.layer_types)}"
            )
        if any(layer_type != "indexed_attention" for layer_type in self.layer_types):
            raise ValueError("Mistral-Large-4 layers must all use indexed_attention")

        if (num_experts := kwargs.get("num_experts")) is not None:
            self.n_routed_experts = num_experts

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_hidden_layers = layers_hidden
        self.num_attention_heads = attention_heads
        self.num_key_value_heads = key_value_heads
        self.n_routed_experts = routed_experts
        self.n_shared_experts = shared_experts
        self.num_experts_per_tok = experts_per_token
        self.n_group = groups
        self.topk_group = topk_group
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_head_dim = qk_head_dim
        self.head_dim = rope_width
        self.v_head_dim = v_head_dim
        self.index_topk = index_topk
        self.index_head_dim = index_head_dim
        self.index_n_heads = index_n_heads
        self.first_k_dense_replace = first_dense
        self.routed_scaling_factor = _positive_float("routed_scaling_factor", self.routed_scaling_factor)
        self.initializer_range = _positive_float("initializer_range", self.initializer_range)
        self.rms_norm_eps = _positive_float("rms_norm_eps", self.rms_norm_eps)
        self.attention_dropout = float(self.attention_dropout)
        if not 0 <= self.attention_dropout <= 1:
            raise ValueError("attention_dropout must be between 0 and 1")
        super().__post_init__(**kwargs)

    @property
    def index_group_size(self) -> int:
        return 1

    @property
    def kv_sharing_modes(self) -> list[str | None]:
        modes = [
            None if layer == self.kv_source_layers[layer] else "reuse"
            for layer in range(self.num_hidden_layers)
        ]
        for layer, mode in enumerate(modes):
            if mode == "reuse" and self.indexer_types[layer] != "shared":
                modes[layer] = "reuse_but_indexer"
        for producer in range(self.num_hidden_layers):
            if producer in self.kv_source_layers[producer + 1 :]:
                modes[producer] = "store"
        return modes


class MistralLarge4VisionConfig(ModelingConfig):
    """Pixtral vision tower configuration (released ``model_type='pixtral'``)."""

    model_type = "pixtral"

    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 30
    num_attention_heads: int = 16
    num_channels: int = 3
    image_size: int | list[int] | tuple[int, int] = 1540
    patch_size: int = 14
    hidden_act: str = "silu"
    attention_dropout: float | int = 0.0
    rope_parameters: dict | None = None
    initializer_range: float = 0.02
    head_dim: int | None = None

    def __post_init__(self, **kwargs):
        hidden_size = _positive_int("hidden_size", self.hidden_size)
        intermediate_size = _positive_int("intermediate_size", self.intermediate_size)
        layers_hidden = _positive_int("num_hidden_layers", self.num_hidden_layers)
        attention_heads = _positive_int("num_attention_heads", self.num_attention_heads)
        channels = _positive_int("num_channels", self.num_channels)
        patch_size = _positive_int("patch_size", self.patch_size)
        if hidden_size % attention_heads:
            raise ValueError("vision hidden_size must be divisible by num_attention_heads")
        derived_head_dim = hidden_size // attention_heads
        if self.head_dim is not None and self.head_dim != derived_head_dim:
            raise ValueError(
                f"vision head_dim must equal hidden_size // num_attention_heads ({derived_head_dim}), got {self.head_dim}"
            )
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_type": "axial", "rope_theta": 10000.0}
        if not isinstance(self.rope_parameters, dict):
            raise ValueError("vision rope_parameters must be a mapping")
        if self.rope_parameters.get("rope_type", "axial") != "axial":
            raise ValueError("Pixtral vision rotary embeddings require rope_type='axial'")
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = layers_hidden
        self.num_attention_heads = attention_heads
        self.num_channels = channels
        self.patch_size = patch_size
        self.head_dim = derived_head_dim
        self.attention_dropout = float(self.attention_dropout)
        if not 0 <= self.attention_dropout <= 1:
            raise ValueError("attention_dropout must be between 0 and 1")
        self.initializer_range = _positive_float("initializer_range", self.initializer_range)
        super().__post_init__(**kwargs)


class MistralLarge4Config(ModelingConfig):
    """Composite Mistral-Large-4 multimodal configuration."""

    model_type = "mistral_large4"
    attribute_map = {
        "image_token_id": "image_token_index",
        "image_token_index": "image_token_index",
    }
    sub_configs_defaults = {
        "text_config": MistralLarge4TextConfig,
        "vision_config": MistralLarge4VisionConfig,
    }

    text_config: dict | MistralLarge4TextConfig | None = None
    vision_config: dict | MistralLarge4VisionConfig | None = None
    image_token_index: int = 10
    projector_hidden_act: str = "gelu"
    vision_feature_layer: int | list[int] = -1
    multimodal_projector_bias: bool = False
    spatial_merge_size: int = 2
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        if not isinstance(self.image_token_index, int) or isinstance(self.image_token_index, bool):
            raise ValueError("image_token_index must be an integer")
        if not isinstance(self.spatial_merge_size, int) or self.spatial_merge_size < 1:
            raise ValueError("spatial_merge_size must be a positive integer")
        if not isinstance(self.projector_hidden_act, str) or not self.projector_hidden_act:
            raise ValueError("projector_hidden_act must be a non-empty activation name")
        if isinstance(self.vision_feature_layer, tuple):
            self.vision_feature_layer = list(self.vision_feature_layer)
        feature_layers = self.vision_feature_layer
        if isinstance(feature_layers, int):
            feature_layers = [feature_layers]
        if not isinstance(feature_layers, list) or not feature_layers or any(
            not isinstance(layer, int) or isinstance(layer, bool) for layer in feature_layers
        ):
            raise ValueError("vision_feature_layer must be an integer or a non-empty list of integers")
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        self.text_config.validate_architecture()
        super().validate_architecture()


__all__ = [
    "MistralLarge4Config",
    "MistralLarge4TextConfig",
    "MistralLarge4VisionConfig",
]
